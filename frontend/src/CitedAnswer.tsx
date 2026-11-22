import type { Link, Parent, Root, Text } from 'mdast';
import { ArrowUpRight } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { safeUrl } from './api';
import type { RetrievalAnswer } from './types';

type Citation = RetrievalAnswer['citations'][number];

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
  onCitation,
}: {
  answer: string;
  citations: RetrievalAnswer['citations'];
  onCitation: (citation: Citation) => void;
}) {
  const byId = new Map<string, Citation>();
  const ambiguous = new Set<string>();
  for (const citation of citations) {
    const id = citation.source_id;
    if (!id || !/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(id) || ambiguous.has(id)) continue;
    const previous = byId.get(id);
    if (previous && previous.document_id !== citation.document_id) {
      byId.delete(id);
      ambiguous.add(id);
    } else if (!previous) byId.set(id, citation);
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
                  title={`查看原文 · ${citation.locator}`}
                  onClick={() => onCitation(citation)}
                >
                  {sourceId}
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
