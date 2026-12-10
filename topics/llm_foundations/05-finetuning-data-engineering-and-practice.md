# 05 微调数据与实战：先验证模板和标签，再扩大模型

> [导航](README.md) · [上一章](04-lora-qlora-and-peft-deep-dive.md) · [下一章](06-inference-prefill-decode-and-kv-cache.md)。PEFT与数据支柱：微调是一项有明确数据、目标和回归验收的训练工程。

## 1. 口头交代、查资料与岗前训练

Prompt像临时任务说明，RAG像可更新档案柜，微调像反复练习稳定行为。数据质量差时更强GPU只会更快拟合错误。LIMA等工作提示精挑示范的价值，但不能推出“1000条永远胜过十万条”这种跨任务定律。

| 路线 | 主要解决 | 更新成本 | 适用与边界 |
| :--- | :--- | :--- | :--- |
| Prompt | 明确指令、上下文约束 | 低 | 不改变权重，长度与稳定性有限 |
| RAG | 动态事实、私有资料、出处 | 索引维护 | 召回、ACL与引用仍需验证 |
| Fine-tuning | 稳定格式、领域行为、蒸馏 | 数据与训练 | 不适合代替实时知识检索 |
| RAG+FT | 稳定使用外部证据的行为 | 两套管道 | 需同时评测检索和模型 |

```mermaid
flowchart TD
  Q["当前失败是什么"] --> P["指令不清：先改Prompt与校验"]
  Q --> R["缺动态事实：RAG"]
  Q --> F["稳定行为反复失败：考虑FT"]
  F --> E["数据、模板、目标与回归集先到位"]
```

## 2. 数据工程五步

第一，规范为messages等统一格式，并用基座原生Chat Template渲染，检查角色、换行、EOS与生成起点。第二，去重、清理截断和不一致样本，保留任务多样性与难度分布；拒答样本不能不看任务就全部删除。第三，合成蒸馏必须核验正确性、来源、许可与模型使用条件，不能把教师流畅输出直接当真。

第四，设计通用回放数据以减少遗忘。10%—20%可作为初始消融区间，不是保证保住所有能力的比例；实际看目标任务、通用回归与格式遵循。第五，按来源、时间、用户或问题族严格划分train/val/hold-out，近重复也要检查。重复调试测试集会让它失去独立性。

### 2.1 JSONL→模板→Loss Mask的精确小例

原始样本为`{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"}]}`。本地教学模板渲染为`user hello assistant world <eos>`；词表给user=4、hello=6、assistant=5、world=7、eos=3，ID是[4,6,5,7,3]。assistant_masks=[0,0,0,1,1]，labels=[-100,-100,-100,7,3]。

移位后logits位置2预测world，位置3预测EOS。assistant标记在本例属于条件，不直接监督；真实模板可能不同。这个小例是可执行教学模板，不冒充某个商业模型的ChatML Token ID。完整ChatML外观应使用其模型原生特殊标记，不用手写近似字符串替代实际tokenizer。

## 3. 现代训练栈与版本差异

transformers加载模型/tokenizer，bitsandbytes提供量化层，PEFT注入adapter，TRL的SFTTrainer管理数据与目标。当前验证环境为transformers5.27、PEFT0.22、TRL1.20；SFTTrainer使用processing_class，不照搬旧tokenizer参数。当前训练配置推荐activation_checkpointing，历史gradient_checkpointing名称在该版本已给出弃用警告。

assistant_only_loss要求模板能够产生assistant token mask，常通过Jinja的generation块标记。仅把开关设True而模板没有相应能力，会失败或得不到正确监督。Prompt-completion数据可用completion_only_loss，二者不要在不理解数据格式时随意叠加。参见[TRL SFT文档](https://huggingface.co/docs/trl/sft_trainer)。

本脚手架显式关闭可选Hub kernel自动替换：`use_kernels=False`。当前Transformers在某些GPU路径会尝试加载额外优化kernel；缺少对应Triton/平台支持时，即使模型、NF4与CUDA本身兼容也会先在加载阶段失败。先用普通受支持路径验证正确性，再在独立环境开启性能优化，不把所有kernel视为训练的必要依赖。

```mermaid
flowchart LR
  D["清洗、划分、回放配比"] --> T["模板与assistant mask验收"]
  T --> Q["浮点或NF4基座"] --> L["PEFT全线性LoRA"]
  L --> S["SFTTrainer：累积、重计算、验证"]
  S --> A["保存adapter、tokenizer、基座版本"] --> E["浮点合并与三维回归"]
```

## 4. 完整脚手架：默认微型SFT，可选真实QLoRA

独立保存为finetune.py。默认不下载模型，构建本地词表和随机微型LLaMA，真实运行PEFT+SFTTrainer两步、评估、保存与合并；只验证训练链路，不宣称语言能力。真实模型需要显式提供`--model`、训练/验证JSONL；`--qlora`要求CUDA与兼容bitsandbytes。默认不合并量化基座，`--merge`在真实模型路径重新加载浮点基座再合并，需要额外内存。

```python
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast)
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

def read_rows(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    for row in rows:
        messages=row['messages']
        if not messages or messages[-1]['role']!='assistant' or not messages[-1]['content'].strip():
            raise ValueError('每条样本必须以非空assistant示范结束')
    return rows
def fingerprint(row):
    return hashlib.sha256(json.dumps(row['messages'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def tiny():
    words=['<pad>','<unk>','<bos>','<eos>','user','assistant','hello','world','good','answer']
    base=Tokenizer(WordLevel(vocab={w:i for i,w in enumerate(words)},unk_token='<unk>'))
    base.pre_tokenizer=WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=base,pad_token='<pad>',unk_token='<unk>',
                                bos_token='<bos>',eos_token='<eos>')
    tok.chat_template="{% for m in messages %}{% if m['role']=='assistant' %}assistant {% generation %}{{ m['content'] }} <eos> {% endgeneration %}{% else %}user {{ m['content'] }} {% endif %}{% endfor %}"
    config=LlamaConfig(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
        pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,
        attn_implementation='eager')
    return tok,LlamaForCausalLM(config)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model');ap.add_argument('--revision',default='main')
    ap.add_argument('--data');ap.add_argument('--eval-data')
    ap.add_argument('--qlora',action='store_true');ap.add_argument('--merge',action='store_true')
    ap.add_argument('--output',default='sft-output');ap.add_argument('--steps',type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(7)
    micro=args.model is None
    if micro and args.qlora:
        raise ValueError('真实QLoRA请显式指定本地或授权模型路径')
    if micro:
        tok,model=tiny()
        train=[{'messages':[{'role':'user','content':a},{'role':'assistant','content':b}]}
               for a,b in [('hello','world'),('good','answer')]]
        valid=[{'messages':[{'role':'user','content':'hello good'},
                            {'role':'assistant','content':'world answer'}]}]
    else:
        if not args.data or not args.eval_data:
            raise ValueError('真实训练必须提供独立训练和验证JSONL')
        train,valid=read_rows(args.data),read_rows(args.eval_data)
        if {fingerprint(r) for r in train}&{fingerprint(r) for r in valid}:
            raise ValueError('训练验证存在完全重复样本')
        tok=AutoTokenizer.from_pretrained(args.model,revision=args.revision,trust_remote_code=False)
        if not tok.chat_template:
            raise ValueError('缺模型原生chat_template')
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        kwargs={'revision':args.revision,'trust_remote_code':False,'use_kernels':False}
        if args.qlora:
            if not torch.cuda.is_available():raise RuntimeError('QLoRA分支需要兼容CUDA环境')
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            kwargs.update(device_map={'':torch.cuda.current_device()},dtype=dtype,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                    bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
        model=AutoModelForCausalLM.from_pretrained(args.model,**kwargs)
        if args.qlora:model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    model.config.use_cache=False
    lora=LoraConfig(r=4 if micro else 16,lora_alpha=8 if micro else 32,
                    target_modules='all-linear',lora_dropout=.05,task_type='CAUSAL_LM')
    bf16=not micro and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    config=SFTConfig(output_dir=args.output,max_steps=args.steps,max_length=64 if micro else 2048,
        per_device_train_batch_size=1,gradient_accumulation_steps=2,learning_rate=1e-3 if micro else 2e-4,
        assistant_only_loss=True,packing=False,activation_checkpointing=True,
        use_cpu=micro,bf16=bf16,fp16=not micro and torch.cuda.is_available() and not bf16,
        optim='paged_adamw_8bit' if args.qlora else 'adamw_torch',
        lr_scheduler_type='cosine',warmup_steps=max(1, int(args.steps*.1)),eval_strategy='steps',eval_steps=1,
        save_strategy='no',logging_steps=1,report_to=[],dataloader_pin_memory=not micro,seed=7)
    trainer=SFTTrainer(model=model,args=config,train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(valid),processing_class=tok,peft_config=lora)
    sample=trainer.train_dataset[0]
    print('prepared input/labels',sample['input_ids'],sample.get('labels'),sample.get('assistant_masks'))
    trainer.train();metrics=trainer.evaluate();assert np.isfinite(metrics['eval_loss'])
    adapter=Path(args.output)/'adapter'
    trainer.save_model(str(adapter));tok.save_pretrained(str(adapter))
    if micro:
        trainer.model.eval()
        ids=torch.tensor([[4,6,5]])
        with torch.no_grad():before=trainer.model(ids).logits
        merged=trainer.model.merge_and_unload()
        with torch.no_grad():after=merged(ids).logits
        torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-5)
        merged.save_pretrained(str(Path(args.output)/'merged'))
    elif args.merge:
        # 重新加载浮点基座；不是把NF4存储直接当浮点矩阵相加。
        base=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,
                                                dtype=torch.bfloat16,device_map='cpu',use_kernels=False)
        merged=PeftModel.from_pretrained(base,str(adapter)).merge_and_unload()
        merged.save_pretrained(str(Path(args.output)/'merged'));tok.save_pretrained(str(Path(args.output)/'merged'))
    print('SFT validation',metrics,'adapter',adapter)

if __name__=='__main__':main()
```

## 5. 三维验收与停止规则

目标任务测试、通用回归、输出格式合规率至少三维一起测，再加安全和事实边界。val loss反弹可提示过拟合，但不应把“固定2—3个epoch”当唯一训练定律；数据规模、重复、学习率和任务不同，最优预算不同。训练前保存基线输出，推理模板、采样和量化配置保持可比。

检查有效assistant mask：若全部-100，训练没有目标；若user也被监督，可能优化了不希望的续写分布；若真实EOS丢掉，停止行为可能异常。修改模板后必须重建相应处理数据，不能把旧缓存继续用于新模板。

真实训练保存基座revision、adapter、tokenizer、chat_template、数据版本、超参数和训练状态。仅adapter文件不足以完整续训，优化器、调度器与随机状态还需checkpoint。合并导出也不代表部署质量已验收，量化后与原adapter路径都需独立回归。

## 6. 踩坑实录与六道自测

1. **开assistant_only_loss却没有有效mask**：模板不支持generation块或答案被截断时可能没有目标。训练前逐条核对已处理labels，统计有效Token数和全mask样本率。

2. **Tokenizer与基座不是同一版本**：特殊ID、词表和角色边界可能不一致。先锁revision，再比较训练与推理的最终ID；新增Token还需正确调整对应词表层。

3. **回放比例变成固定配方**：相同10%在不同数据规模与难度下作用不同。至少比较无回放、一个起始比例与更高比例，同时测目标提升和通用退化。

4. **反复窥视hold-out再调参**：测试集逐渐变成验证集，分数失去独立性。按问题族或来源划分，开发只看val，冻结配置后再做一次最终验收。

5. **QLoRA直接导出就宣布完成**：保存adapter不等于可部署模型，也不等于可完整续训。按用途保存状态，浮点合并需额外内存，部署量化后重新跑回归。

6. **只看train loss下降**：可能只是记住示范或学会冗长格式。保存基线，固定推理条件，同时测目标、通用、格式与事实边界，出现退化时回查数据和mask。

1. **问：默认实验是不是QLoRA性能测试？** 答：不是，是随机微型模型的真实PEFT/TRL训练链路验收；真实NF4分支需指定模型和硬件。
2. **问：pad=eos一定错吗？** 答：不，关键是按实际padding位置mask，不删真实EOS监督。
3. **问：10%回放保证不遗忘？** 答：不，需作为消融起点并测通用回归。
4. **问：processing_class为何出现？** 答：它是本验证版本SFTTrainer使用的处理器入口，不照搬旧tokenizer参数。
5. **问：动态价格该微调吗？** 答：通常用检索或工具供事实，FT可训练稳定使用证据的行为。
6. **问：保存adapter后还缺什么？** 答：基座版本、模板、数据、配置和续训状态，以及独立回归结果。
