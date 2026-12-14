/**
 * Remark plugin that converts ```il-sim and ```il-quiz fenced blocks into
 * declarative interactive widget slots before Shiki runs (no unknown-language warnings).
 */

const WIDGET_LANGS = new Set(['il-sim', 'il-quiz']);

function escapeForJsonScript(raw) {
  return raw.replace(/<\/script/gi, '<\\/script');
}

function walkTree(node) {
  if (!node || !Array.isArray(node.children)) return;
  for (let i = 0; i < node.children.length; i++) {
    const child = node.children[i];
    if (child.type === 'code' && typeof child.lang === 'string') {
      const lang = child.lang.trim().toLowerCase();
      if (WIDGET_LANGS.has(lang)) {
        const json = escapeForJsonScript(child.value || '{}');
        node.children[i] = {
          type: 'html',
          value: `<div class="il-widget-slot" data-il-widget="${lang}"><script type="application/json">${json}</script></div>`,
        };
        continue;
      }
    }
    walkTree(child);
  }
}

export function remarkInteractiveWidgets() {
  return (tree) => {
    walkTree(tree);
  };
}
