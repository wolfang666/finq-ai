/**
 * Normalize a small set of common LLM Markdown-output quirks before rendering.
 * We intentionally do not strip Markdown syntax: ReactMarkdown handles that.
 */
export function normalizeMarkdown(content) {
  let text = String(content ?? "").trim();

  // Some providers occasionally wrap the whole answer in a Markdown fence.
  const fenced = text.match(/^```(?:markdown|md|text)?\s*\n([\s\S]*?)\n```$/i);
  if (fenced) text = fenced[1].trim();

  // Undo only common provider escaping of Markdown punctuation.
  return text
    .replace(/\\(\*\*)/g, "$1")
    .replace(/\\__/g, "__")
    .replace(/\\_/g, "_")
    .replace(/\\`/g, "`");
}
