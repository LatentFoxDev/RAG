import type { Link, Parent, Root, Text } from 'mdast';
import { ArrowUpRight } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { safeUrl } from './api';
import type { Evidence, VisualReference } from './types';

type CitationTarget = { kind: 'text'; source: Evidence } | { kind: 'page'; source: VisualReference };

const excludedNodes = new Set([
  'code',
  'inlineCode',
  'link',
  'linkReference',
  'image',
  'imageReference',
  'definition',
  'html',
]);

function markCitations(sourceIds: ReadonlySet<string>) {
  return function citationPlugin() {
    return (tree: Root) => {
      function visit(parent: Parent) {
        for (let index = 0; index < parent.children.length; index += 1) {
          const node = parent.children[index];
          if (excludedNodes.has(node.type)) continue;
          if (node.type !== 'text') {
            if ('children' in node) visit(node as Parent);
            continue;
          }

          const parts: (Text | Link)[] = [];
          let offset = 0;
          for (const match of node.value.matchAll(/\[([A-Za-z][A-Za-z0-9_-]{0,63})\]/g)) {
            const sourceId = match[1];
            if (!sourceIds.has(sourceId)) continue;
            const start = match.index;
            if (start > offset) parts.push({ type: 'text', value: node.value.slice(offset, start) });
            parts.push({
              type: 'link',
              url: `#evidence-${sourceId}`,
              // Only links inserted here are citation controls. A model-written
              // Markdown link to the same fragment must not impersonate one.
              data: { hProperties: { 'data-citation-id': sourceId } },
              children: [{ type: 'text', value: sourceId }],
            });
            offset = start + match[0].length;
          }
          if (!parts.length) continue;
          if (offset < node.value.length) parts.push({ type: 'text', value: node.value.slice(offset) });
          parent.children.splice(index, 1, ...parts);
          index += parts.length - 1;
        }
      }
      visit(tree);
    };
  };
}

export function CitedAnswer({
  answer,
  citations,
  visualReferences = [],
  onCitation,
  onVisualCitation,
}: {
  answer: string;
  citations: Evidence[];
  visualReferences?: VisualReference[];
  onCitation: (citation: Evidence) => void;
  onVisualCitation?: (reference: VisualReference) => void;
}) {
  const byId = new Map<string, CitationTarget>();
  const ambiguous = new Set<string>();
  const targets: CitationTarget[] = citations.map((source) => ({ kind: 'text', source }));
  if (onVisualCitation) {
    targets.push(...visualReferences.map((source): CitationTarget => ({ kind: 'page', source })));
  }
  for (const target of targets) {
    const id = target.source.source_id;
    if (!id || !/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(id) || ambiguous.has(id)) continue;
    const previous = byId.get(id);
    if (
      previous &&
      (previous.kind !== target.kind ||
        previous.source.document_id !== target.source.document_id ||
        previous.source.locator !== target.source.locator ||
        (previous.kind === 'page' &&
          target.kind === 'page' &&
          (previous.source.page_number !== target.source.page_number ||
            previous.source.pdf_sha256 !== target.source.pdf_sha256 ||
            previous.source.image_sha256 !== target.source.image_sha256)))
    ) {
      byId.delete(id);
      ambiguous.add(id);
    } else if (!previous) byId.set(id, target);
  }

  return (
    <div className="markdown cited-answer">
      <ReactMarkdown
        skipHtml
        remarkPlugins={[remarkGfm, markCitations(new Set(byId.keys()))]}
        components={{
          a: ({ href, children, node }) => {
            const sourceId = node?.properties['dataCitationId'] ?? node?.properties['data-citation-id'];
            const citation = typeof sourceId === 'string' ? byId.get(sourceId) : undefined;
            if (citation) {
              return (
                <button
                  type="button"
                  className="inline-citation"
                  aria-label={`核对引用 ${sourceId}`}
                  title={
                    citation.kind === 'page'
                      ? `查看 ${citation.source.title} · 第 ${citation.source.page_number} 页`
                      : `查看原文 · ${citation.source.locator}`
                  }
                  onClick={() => {
                    if (citation.kind === 'page') onVisualCitation?.(citation.source);
                    else onCitation(citation.source);
                  }}
                >
                  [{sourceId}]{citation.kind === 'page' ? ` · 第 ${citation.source.page_number} 页` : ''}
                </button>
              );
            }
            const url = safeUrl(href);
            return url ? (
              <a href={url} target="_blank" rel="noopener noreferrer">
                {children}
                <ArrowUpRight size={12} />
              </a>
            ) : (
              <span>{children}</span>
            );
          },
          img: ({ alt }) => <span className="muted">[图片：{alt || '远程图片未自动加载'}]</span>,
        }}
      >
        {answer}
      </ReactMarkdown>
    </div>
  );
}
