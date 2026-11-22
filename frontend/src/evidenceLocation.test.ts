import { describe, expect, it } from 'vitest';
import { locateEvidence } from './evidenceLocation';

const span = (start: number, end: number, match_count = 1) => ({
  start,
  end,
  match_count,
  offset_basis: 'unicode_codepoints_0based_half_open',
});

describe('stored evidence locations', () => {
  it('locates the specified occurrence even when the quotation also occurs earlier', () => {
    const content = '旧段：相同结论。\n新段：相同结论。';
    const prefix = '旧段：相同结论。\n';
    const chunk = '新段：相同结论。';
    const start = Array.from(prefix).length;
    const end = start + Array.from(chunk).length;
    const result = locateEvidence(content, '相同结论', `第 2 页 · 字符 ${start + 1}–${end}`, span(3, 7));
    expect(result.index).toBe(content.lastIndexOf('相同结论'));
    expect(result.warning).toBe('');
  });

  it('interprets Python character offsets as Unicode code points, not JS UTF-16 units', () => {
    const content = '😀前缀\n😀证据原文结束';
    const result = locateEvidence(content, '证据原文', '正文 · 字符 5–11', span(1, 5));
    expect(result.index).toBe(content.indexOf('证据原文'));
  });

  it('discloses ambiguity when a verified excerpt occurs multiple times in a chunk', () => {
    const content = '同样的证据。同样的证据。';
    const result = locateEvidence(content, '同样的证据', '正文 · 字符 1–12', span(0, 5, 2));
    expect(result.index).toBe(0);
    expect(result.warning).toContain('2 处相同引文');
  });

  it('never silently falls back when the stored offset or range does not match', () => {
    const content = '这是引文。另有引文。';
    expect(locateEvidence(content, '引文', '正文 · 字符 1–5', span(0, 2)).index).toBe(-1);
    expect(locateEvidence(content, '引文', '正文 · 字符 500–900').index).toBe(-1);
    expect(locateEvidence(content, '不存在', '正文 · 字符 1–5').index).toBe(-1);
  });

  it('supports unique historical quotes but refuses ambiguous historical locations', () => {
    expect(locateEvidence('旧文档中的唯一引文', '唯一引文', '第 1 页').index).toBeGreaterThanOrEqual(0);
    const duplicate = locateEvidence('证据文字，之后又是证据文字。', '证据文字', '第 1 页');
    expect(duplicate.index).toBe(-1);
    expect(duplicate.warning).toContain('多处相同引文');
  });
});
