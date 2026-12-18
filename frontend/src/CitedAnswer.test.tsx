import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { CitedAnswer } from './CitedAnswer';
import type { RetrievalAnswer } from './types';

const citations: RetrievalAnswer['citations'] = [
  { source_id: 'T1', document_id: 'paper-a', quote: '支持结论的原文', locator: '第 2 页' },
  { source_id: 'P2', document_id: 'paper-b', quote: '图表中的证据', locator: '第 4 页' },
];

describe('CitedAnswer', () => {
  it('opens the verified PDF page directly from its inline source ID', async () => {
    const visual = {
      source_id: 'P3',
      document_id: 'paper-b',
      page_number: 7,
      title: '论文',
      locator: '第 7 页',
      pdf_sha256: 'a'.repeat(64),
      image_sha256: 'b'.repeat(64),
    };
    const onVisualCitation = vi.fn();
    const onCitation = vi.fn();
    render(
      <CitedAnswer
        answer="表格结果。[P3] 未知页。[P4]"
        citations={citations}
        visualReferences={[visual]}
        onCitation={onCitation}
        onVisualCitation={onVisualCitation}
      />,
    );
    const reference = screen.getByRole('button', { name: '核对引用 P3' });
    expect(reference).toHaveTextContent('[P3] · 第 7 页');
    await userEvent.click(reference);
    expect(onVisualCitation).toHaveBeenCalledExactlyOnceWith(visual);
    expect(onCitation).not.toHaveBeenCalled();
    expect(reference.parentElement).toHaveTextContent('未知页。[P4]');
    expect(screen.queryByRole('button', { name: '核对引用 P4' })).not.toBeInTheDocument();
  });

  it('opens the exact stored citation and leaves unknown source IDs as text', async () => {
    const open = vi.fn();
    render(
      <CitedAnswer
        answer="第一条结论。[T1] 图表结论。[P2] 未知来源。[T9]"
        citations={citations}
        onCitation={open}
      />,
    );
    await userEvent.click(screen.getByRole('button', { name: '核对引用 P2' }));
    expect(open).toHaveBeenCalledExactlyOnceWith(citations[1]);
    expect(screen.getAllByRole('button')).toHaveLength(2);
    expect(screen.getByText(/未知来源。\[T9\]/)).toBeVisible();
  });

  it('does not rewrite code, existing links, or source-looking link fragments', () => {
    const { container } = render(
      <CitedAnswer
        answer={
          '`[T1]`\n\n```text\n[T1]\n```\n\n[[T1]](https://example.org)\n\n[普通链接](#evidence-T1)\n\n真正引用 [T1]'
        }
        citations={citations}
        onCitation={vi.fn()}
      />,
    );
    expect(screen.getAllByRole('button')).toHaveLength(1);
    expect(container.querySelectorAll('code')).toHaveLength(2);
    for (const element of container.querySelectorAll('code')) {
      expect(element).toHaveTextContent('[T1]');
      expect(within(element).queryByRole('button')).not.toBeInTheDocument();
    }
    const link = screen.getByRole('link', { name: '[T1]' });
    expect(link).toHaveAttribute('href', 'https://example.org/');
    expect(within(link).queryByRole('button')).not.toBeInTheDocument();
    expect(screen.getByText('普通链接').tagName).toBe('SPAN');
  });

  it('does not render unsafe HTML, unsafe links, or remote images', () => {
    const { container } = render(
      <CitedAnswer
        answer={
          '<script>alert(1)</script>\n\n<a data-citation-id="T1" href="javascript:alert(1)">假的引用</a>\n\n[恶意链接](javascript:alert%281%29)\n\n![外部图片](https://example.org/tracker.png)\n\n[正常来源](https://example.org/paper)'
        }
        citations={citations}
        onCitation={vi.fn()}
      />,
    );
    expect(container.querySelector('script, iframe, img')).toBeNull();
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: '恶意链接' })).not.toBeInTheDocument();
    expect(screen.getByText('[图片：外部图片]')).toBeVisible();
    const link = screen.getByRole('link', { name: '正常来源' });
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(link).toHaveAttribute('target', '_blank');
    expect(screen.getAllByRole('link')).toHaveLength(1);
  });

  it('does not guess an original document when a source ID is ambiguous or missing', () => {
    render(
      <CitedAnswer
        answer="无法确认来源。[T1] [T2]"
        citations={[
          citations[0],
          { ...citations[1], source_id: 'T1' },
          { document_id: 'paper-c', quote: '没有编号', locator: '第 6 页' },
        ]}
        onCitation={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
    expect(screen.getByText('无法确认来源。[T1] [T2]')).toBeVisible();
  });
});
