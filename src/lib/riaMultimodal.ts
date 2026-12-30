export interface ColorSwatch {
  hex: string;
  name: string;
  share: number;
}

export interface ImageAnalysis {
  width: number;
  height: number;
  aspectRatio: string;
  orientation: 'landscape' | 'portrait' | 'square';
  brightness: number; // 0..1
  brightnessLabel: 'dark' | 'balanced' | 'bright';
  contrast: number; // 0..1
  detailDensity: 'minimal' | 'moderate' | 'detailed';
  dominantColors: ColorSwatch[];
  isSvg: boolean;
  svgSummary?: {
    shapes: number;
    paths: number;
    texts: string[];
    gradients: number;
  };
  summary: string;
}

export interface FileAnalysis {
  name: string;
  kind: 'csv' | 'json' | 'code' | 'markdown' | 'text' | 'html' | 'css' | 'svg';
  lines: number;
  words: number;
  chars: number;
  keyTerms: string[];
  summary: string;
  details: string[];
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'your', 'have', 'are', 'was',
  'were', 'will', 'would', 'could', 'should', 'what', 'when', 'where', 'which', 'who',
  'how', 'why', 'into', 'onto', 'upon', 'about', 'above', 'below', 'under', 'over',
  'been', 'being', 'does', 'done', 'also', 'just', 'than', 'then', 'them', 'they',
  'their', 'there', 'here', 'some', 'more', 'most', 'only', 'very', 'even', 'much',
  'such', 'each', 'make', 'made', 'like', 'know', 'can', 'not', 'but', 'all', 'any',
  'you', 'our', 'out', 'use', 'used', 'using', 'yes', 'let', 'its', 'it', 'is', 'in',
  'on', 'at', 'to', 'of', 'as', 'by', 'or', 'an', 'be', 'do', 'if', 'no', 'so', 'up',
  'we', 'me', 'my', 'he', 'she', 'his', 'her', 'him',
]);

function rgbToFriendlyName(r: number, g: number, b: number): string {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const lum = (max + min) / 510;
  const sat = max === min ? 0 : (max - min) / (lum > 0.5 ? 510 - max - min : max + min);

  if (lum < 0.14) return 'charcoal black';
  if (lum > 0.9 && sat < 0.2) return 'clean white';
  if (sat < 0.14) return lum < 0.45 ? 'deep gray' : lum < 0.72 ? 'cool gray' : 'soft light gray';

  const d = max - min;
  let h = 0;
  if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
  else if (max === g) h = ((b - r) / d + 2) * 60;
  else h = ((r - g) / d + 4) * 60;

  const tone = lum < 0.35 ? 'deep ' : lum > 0.75 ? 'light ' : '';
  if (h < 18 || h >= 340) return `${tone}red`;
  if (h < 45) return `${tone}orange`;
  if (h < 68) return `${tone}gold`;
  if (h < 155) return `${tone}green`;
  if (h < 195) return `${tone}teal`;
  if (h < 250) return `${tone}blue`;
  if (h < 290) return `${tone}indigo`;
  return `${tone}plum`;
}

function toHex(n: number): string {
  return Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0');
}

function simplifyAspect(w: number, h: number): string {
  if (!w || !h) return 'unknown';
  const ratio = w / h;
  if (Math.abs(ratio - 16 / 9) < 0.1) return '16:9';
  if (Math.abs(ratio - 4 / 3) < 0.08) return '4:3';
  if (Math.abs(ratio - 3 / 2) < 0.08) return '3:2';
  if (Math.abs(ratio - 1) < 0.08) return '1:1';
  if (Math.abs(ratio - 9 / 16) < 0.08) return '9:16';
  if (Math.abs(ratio - 3 / 4) < 0.08) return '3:4';
  return `${ratio.toFixed(2)}:1`;
}

function extractKeywords(text: string, limit = 8): string[] {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s_'-]/g, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 3 && !STOPWORDS.has(t) && !/^\d+$/.test(t));
  const counts = new Map<string, number>();
  for (const t of tokens) counts.set(t, (counts.get(t) || 0) + 1);
  return Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([w]) => w);
}

/**
 * Pure-client canvas image inspector (runs in <5ms on a downsampled thumbnail).
 * Extracts dimensions, palette, brightness, contrast, edge detail, and SVG structure.
 */
export async function analyzeImageInBrowser(
  dataUrl: string,
  mimeType: string,
  svgText?: string
): Promise<ImageAnalysis | undefined> {
  const isSvg = mimeType === 'image/svg+xml' || Boolean(svgText?.includes('<svg'));
  let svgSummary: ImageAnalysis['svgSummary'];

  if (isSvg && svgText) {
    const shapes = (svgText.match(/<(rect|circle|ellipse|polygon|polyline|line)\b/gi) || []).length;
    const paths = (svgText.match(/<path\b/gi) || []).length;
    const gradients = (svgText.match(/<(linearGradient|radialGradient)\b/gi) || []).length;
    const textMatches = Array.from(svgText.matchAll(/<text[^>]*>([\s\S]*?)<\/text>/gi))
      .map((m) => m[1].replace(/<[^>]+>/g, '').trim())
      .filter(Boolean)
      .slice(0, 6);
    svgSummary = { shapes, paths, texts: textMatches, gradients };
  }

  if (typeof document === 'undefined' || typeof Image === 'undefined') {
    return undefined;
  }

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Image decode failed'));
      el.src = dataUrl;
    });

    const width = img.naturalWidth || img.width || 0;
    const height = img.naturalHeight || img.height || 0;
    const maxDim = 96;
    const scale = Math.min(1, maxDim / Math.max(1, width, height));
    const sw = Math.max(1, Math.round(width * scale));
    const sh = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = sw;
    canvas.height = sh;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return undefined;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, sw, sh);
    ctx.drawImage(img, 0, 0, sw, sh);
    const { data } = ctx.getImageData(0, 0, sw, sh);

    const buckets = new Map<string, { r: number; g: number; b: number; count: number }>();
    let lumSum = 0;
    let lumSqSum = 0;
    let edgeHits = 0;
    const totalPixels = sw * sh;

    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const idx = (y * sw + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
        lumSum += lum;
        lumSqSum += lum * lum;

        // Quantize to 32-step buckets for crisp dominant swatch detection
        const qr = Math.min(255, Math.round(r / 32) * 32);
        const qg = Math.min(255, Math.round(g / 32) * 32);
        const qb = Math.min(255, Math.round(b / 32) * 32);
        const key = `${qr},${qg},${qb}`;
        const existing = buckets.get(key);
        if (existing) {
          existing.r += r;
          existing.g += g;
          existing.b += b;
          existing.count++;
        } else {
          buckets.set(key, { r, g, b, count: 1 });
        }

        if (x > 0 && y > 0) {
          const leftIdx = idx - 4;
          const topIdx = idx - sw * 4;
          const diff =
            Math.abs(r - data[leftIdx]) +
            Math.abs(g - data[leftIdx + 1]) +
            Math.abs(b - data[leftIdx + 2]) +
            Math.abs(r - data[topIdx]) +
            Math.abs(g - data[topIdx + 1]) +
            Math.abs(b - data[topIdx + 2]);
          if (diff > 95) edgeHits++;
        }
      }
    }

    const avgLum = lumSum / Math.max(1, totalPixels);
    const variance = Math.max(0, lumSqSum / Math.max(1, totalPixels) - avgLum * avgLum);
    const contrast = Math.min(1, Math.sqrt(variance) * 2.2);
    const edgeRatio = edgeHits / Math.max(1, totalPixels);
    const detailDensity: ImageAnalysis['detailDensity'] =
      edgeRatio < 0.08 ? 'minimal' : edgeRatio < 0.24 ? 'moderate' : 'detailed';
    const brightnessLabel: ImageAnalysis['brightnessLabel'] =
      avgLum < 0.34 ? 'dark' : avgLum > 0.72 ? 'bright' : 'balanced';

    const dominantColors: ColorSwatch[] = Array.from(buckets.values())
      .sort((a, b) => b.count - a.count)
      .slice(0, 5)
      .map((bkt) => {
        const rr = bkt.r / bkt.count;
        const gg = bkt.g / bkt.count;
        const bb = bkt.b / bkt.count;
        return {
          hex: `#${toHex(rr)}${toHex(gg)}${toHex(bb)}`,
          name: rgbToFriendlyName(rr, gg, bb),
          share: Math.round((bkt.count / Math.max(1, totalPixels)) * 100),
        };
      });

    const orientation: ImageAnalysis['orientation'] =
      width > height * 1.1 ? 'landscape' : height > width * 1.1 ? 'portrait' : 'square';
    const aspectRatio = simplifyAspect(width, height);
    const paletteDesc = dominantColors
      .slice(0, 3)
      .map((c) => `${c.name} (${c.hex}, ${c.share}%)`)
      .join(', ');

    const parts = [
      `${orientation} ${isSvg ? 'vector SVG' : 'image'} (${width}×${height}px, ${aspectRatio})`,
      `${brightnessLabel} tone with ${detailDensity} visual detail`,
      `dominant colors: ${paletteDesc}`,
    ];
    if (svgSummary) {
      parts.push(
        `${svgSummary.shapes} shape(s), ${svgSummary.paths} path(s), ${svgSummary.gradients} gradient(s)` +
          (svgSummary.texts.length ? `; text labels: "${svgSummary.texts.join('", "')}"` : '')
      );
    }

    return {
      width,
      height,
      aspectRatio,
      orientation,
      brightness: Number(avgLum.toFixed(2)),
      brightnessLabel,
      contrast: Number(contrast.toFixed(2)),
      detailDensity,
      dominantColors,
      isSvg,
      svgSummary,
      summary: parts.join(' · '),
    };
  } catch {
    return undefined;
  }
}

/**
 * Fast structured analysis for text, CSV, JSON, code, HTML, CSS, SVG, and Markdown files.
 */
export function analyzeFileContent(name: string, content: string, mimeType = ''): FileAnalysis {
  const lowerName = name.toLowerCase();
  const linesArr = content.split(/\r?\n/);
  const lines = linesArr.length;
  const words = content.split(/\s+/).filter(Boolean).length;
  const chars = content.length;
  const keyTerms = extractKeywords(content, 8);
  const details: string[] = [];

  let kind: FileAnalysis['kind'] = 'text';
  if (lowerName.endsWith('.csv') || mimeType.includes('csv')) kind = 'csv';
  else if (lowerName.endsWith('.json') || mimeType.includes('json')) kind = 'json';
  else if (lowerName.endsWith('.svg') || mimeType.includes('svg')) kind = 'svg';
  else if (lowerName.endsWith('.html') || lowerName.endsWith('.htm')) kind = 'html';
  else if (lowerName.endsWith('.css')) kind = 'css';
  else if (lowerName.endsWith('.md') || lowerName.endsWith('.markdown')) kind = 'markdown';
  else if (/\.(js|ts|tsx|jsx|py|java|go|rs|sql|c|cpp|sh|php|rb)$/i.test(lowerName)) kind = 'code';

  let summary = `${kind.toUpperCase()} file with ${lines} line(s) and ${words} word(s).`;

  if (kind === 'csv') {
    const nonEmpty = linesArr.filter((l) => l.trim().length > 0);
    if (nonEmpty.length > 0) {
      const headers = nonEmpty[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
      const dataRows = nonEmpty.slice(1).map((r) => r.split(',').map((c) => c.trim().replace(/^"|"$/g, '')));
      summary = `CSV dataset with ${dataRows.length} row(s) and ${headers.length} column(s): ${headers.slice(0, 8).join(', ')}.`;
      headers.slice(0, 6).forEach((col, ci) => {
        const nums = dataRows
          .map((r) => parseFloat(r[ci] || ''))
          .filter((n) => Number.isFinite(n));
        if (nums.length >= Math.max(1, Math.floor(dataRows.length * 0.5))) {
          const min = Math.min(...nums);
          const max = Math.max(...nums);
          const avg = nums.reduce((a, b) => a + b, 0) / nums.length;
          details.push(`Column **${col}** (numeric): min ${min}, max ${max}, avg ${avg.toFixed(2)}`);
        } else {
          const unique = new Set(dataRows.map((r) => r[ci]).filter(Boolean)).size;
          details.push(`Column **${col}** (text): ${unique} unique value(s)`);
        }
      });
    }
  } else if (kind === 'json') {
    try {
      const parsed = JSON.parse(content) as unknown;
      if (Array.isArray(parsed)) {
        summary = `JSON array containing ${parsed.length} item(s).`;
        if (parsed[0] && typeof parsed[0] === 'object') {
          details.push(`Sample item keys: ${Object.keys(parsed[0] as Record<string, unknown>).slice(0, 12).join(', ')}`);
        }
      } else if (parsed && typeof parsed === 'object') {
        const keys = Object.keys(parsed as Record<string, unknown>);
        summary = `JSON object with ${keys.length} top-level key(s): ${keys.slice(0, 10).join(', ')}.`;
        for (const k of keys.slice(0, 6)) {
          const v = (parsed as Record<string, unknown>)[k];
          const t = Array.isArray(v) ? `array(${v.length})` : v === null ? 'null' : typeof v;
          details.push(`\`${k}\`: ${t}`);
        }
      }
    } catch {
      summary = `JSON file (${lines} lines) — contains syntax issues that prevented strict parsing.`;
    }
  } else if (kind === 'code') {
    const fnNames = Array.from(
      content.matchAll(/(?:function|def|fn|class|interface|type|export\s+(?:async\s+)?function|const)\s+([A-Za-z_][A-Za-z0-9_]*)/g)
    )
      .map((m) => m[1])
      .filter((v, i, arr) => arr.indexOf(v) === i)
      .slice(0, 10);
    const imports = (content.match(/^(?:import|from|require\()/gm) || []).length;
    const todos = (content.match(/\b(TODO|FIXME|HACK)\b/g) || []).length;
    summary = `Source code (${lines} lines, ${imports} import(s))` + (fnNames.length ? ` defining: ${fnNames.join(', ')}.` : '.');
    if (fnNames.length) details.push(`Symbols: ${fnNames.map((n) => `\`${n}\``).join(', ')}`);
    if (todos > 0) details.push(`Found ${todos} TODO/FIXME marker(s).`);
  } else if (kind === 'svg') {
    const shapes = (content.match(/<(rect|circle|ellipse|polygon|polyline|line)\b/gi) || []).length;
    const paths = (content.match(/<path\b/gi) || []).length;
    summary = `SVG vector graphic (${shapes} shape(s), ${paths} path(s), ${chars} bytes).`;
  } else if (kind === 'markdown') {
    const headings = linesArr
      .filter((l) => /^#{1,4}\s+/.test(l))
      .map((l) => l.replace(/^#+\s+/, '').trim())
      .slice(0, 8);
    const bullets = linesArr.filter((l) => /^\s*[-*]\s+/.test(l)).length;
    summary = `Markdown document (${lines} lines, ${words} words, ${bullets} bullet item(s)).`;
    if (headings.length) details.push(`Headings: ${headings.join(' · ')}`);
  } else if (kind === 'html') {
    const titleMatch = content.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const tags = (content.match(/<[a-z][a-z0-9]*\b/gi) || []).length;
    summary = `HTML document (${lines} lines, ~${tags} element(s))` + (titleMatch ? ` titled "${titleMatch[1].trim()}".` : '.');
  } else if (kind === 'css') {
    const rules = (content.match(/\{/g) || []).length;
    const vars = (content.match(/--[a-z0-9-]+/gi) || []).length;
    summary = `CSS stylesheet (${lines} lines, ~${rules} rule block(s), ${vars} custom property usage(s)).`;
  } else if (keyTerms.length > 0) {
    details.push(`Key themes: ${keyTerms.join(', ')}`);
  }

  return { name, kind, lines, words, chars, keyTerms, summary, details };
}
