const plainText = (node) => node.type === 'text' ? node.value : (node.children || []).map(plainText).join('');
const imageParagraph = (node) => node?.tagName === 'p' && node.children?.filter((child) => child.type !== 'text' || child.value.trim()).length === 1
  && node.children.some((child) => child.tagName === 'img');
const captionParagraph = (node) => node?.tagName === 'p' && node.children?.some((child) => child.tagName === 'em')
  && node.children.every((child) => child.tagName === 'em' || (child.type === 'text' && !child.value.trim()));

/** Build semantic galleries at compile time, preserving image nodes for Astro optimization. */
export function rehypeCardGallery() {
  return (tree) => {
    const nodes = tree.children;
    let inCards = false;
    for (let i = 0; i < nodes.length; i++) {
      if (/^h[12]$/.test(nodes[i].tagName || '')) {
        const headingText = plainText(nodes[i]).trim();
        inCards = /^4\.\s*.*知识卡片/.test(headingText) || /^今日知识卡片预览/.test(headingText);
      }
      if (!inCards || !imageParagraph(nodes[i])) continue;
      const figures = [];
      let end = i;
      while (imageParagraph(nodes[end])) {
        const children = [...nodes[end].children];
        end++;
        while (nodes[end]?.type === 'text' && !nodes[end].value.trim()) end++;
        if (captionParagraph(nodes[end])) {
          children.push({ type: 'element', tagName: 'figcaption', properties: {}, children: nodes[end].children });
          end++;
          while (nodes[end]?.type === 'text' && !nodes[end].value.trim()) end++;
        }
        figures.push({ type: 'element', tagName: 'figure', properties: { className: ['knowledge-card'] }, children });
      }
      nodes.splice(i, end - i, { type: 'element', tagName: 'div', properties: { className: ['card-gallery'] }, children: figures });
    }
  };
}
