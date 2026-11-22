import type { EvidenceSpan } from './types';

export type EvidenceLocation = { index: number; warning: string };

/** Locate a quote using stored Python code-point offsets, validating all boundaries. */
export function locateEvidence(
  content: string,
  quote: string,
  locator?: string,
  span?: EvidenceSpan,
): EvidenceLocation {
  if (!quote) return { index: -1, warning: '' };
  const match = locator?.match(/字符\s*(\d+)\s*[–-]\s*(\d+)\s*$/);
  if (match) {
    const chars = Array.from(content);
    const start = Number(match[1]) - 1;
    const end = Number(match[2]);
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end <= start ||
      end > chars.length
    )
      return { index: -1, warning: '记录的原文位置无效，请人工核对' };
    const chunk = chars.slice(start, end);
    const prefix = chars.slice(0, start).join('').length;
    if (span) {
      if (
        span.offset_basis !== 'unicode_codepoints_0based_half_open' ||
        !Number.isSafeInteger(span.start) ||
        !Number.isSafeInteger(span.end) ||
        !Number.isSafeInteger(span.match_count) ||
        span.start < 0 ||
        span.end <= span.start ||
        span.end > chunk.length ||
        span.match_count < 1 ||
        chunk.slice(span.start, span.end).join('') !== quote
      )
        return { index: -1, warning: '引用位置与保存的原文不一致，请人工核对' };
      return {
        index: prefix + chunk.slice(0, span.start).join('').length,
        warning:
          span.match_count > 1 ? `该片段中有 ${span.match_count} 处相同引文，显示首次匹配；请核对上下文` : '',
      };
    }
    const chunkText = chunk.join('');
    const first = chunkText.indexOf(quote);
    if (first < 0) return { index: -1, warning: '指定片段内未找到引文，请人工核对' };
    if (first !== chunkText.lastIndexOf(quote))
      return { index: -1, warning: '指定片段内存在多处相同引文，请人工核对' };
    return { index: prefix + first, warning: '' };
  }
  // Historical records may not carry character locations; never guess among duplicates.
  const first = content.indexOf(quote);
  if (first < 0) return { index: -1, warning: '未找到完全匹配的引文，请人工核对' };
  if (first !== content.lastIndexOf(quote))
    return { index: -1, warning: '原文中存在多处相同引文，旧记录缺少精确位置，请人工核对' };
  return {
    index: first,
    warning: span ? '缺少可验证的片段范围，按全文唯一匹配定位，请核对上下文' : '',
  };
}
