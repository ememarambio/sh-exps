import katex from 'katex'

export function renderTex(tex: string, displayMode = false): string {
  return katex.renderToString(tex, {
    throwOnError: false,
    displayMode,
    strict: false,
  })
}

/**
 * Replaces inline $...$ math segments inside a text/HTML string with KaTeX HTML.
 */
export function renderInlineMath(text: string): string {
  if (!text) return ''
  return text.replace(/\$([^$]+)\$/g, (_, expr: string) => renderTex(expr, false))
}
