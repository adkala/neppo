import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import astroExpressiveCode from "astro-expressive-code";

import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

import type { Element, Nodes, Root } from "hast";

function textOf(node: Nodes): string {
  if (node.type === "text") return node.value;
  if ("children" in node) return node.children.map((c) => textOf(c)).join("");
  return "";
}

// Results tables follow DL v1: the presented method's column head is blue,
// "DNC" (did not converge) is orange, and "N/A" is muted. See global.css.
function rehypeResultTables() {
  const mark = (el: Element, cls: string) => {
    const prev = el.properties.className;
    const list = Array.isArray(prev) ? prev : prev ? [String(prev)] : [];
    el.properties.className = [...list, cls];
  };
  // Walk every node with children, not only HTML elements: in MDX a table
  // inside a JSX <figure> sits under an mdxJsxFlowElement node.
  const walk = (node: Nodes) => {
    if (!("children" in node)) return;
    for (const child of node.children as Nodes[]) {
      if (
        child.type === "element" &&
        (child.tagName === "th" || child.tagName === "td")
      ) {
        const t = textOf(child).trim();
        if (child.tagName === "th" && t === "NePPO") mark(child, "ours");
        else if (t === "DNC") mark(child, "fail");
        else if (t === "N/A") mark(child, "na");
      }
      walk(child);
    }
  };
  return (tree: Root) => walk(tree);
}

// https://astro.build/config
export default defineConfig({
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex, rehypeResultTables],
  },
  integrations: [
    // DL v1: square corners, Geist Mono, the grey panel, a near-monochrome theme.
    astroExpressiveCode({
      themes: ["min-light"],
      useDarkModeMediaQuery: false,
      styleOverrides: {
        borderRadius: "0",
        borderWidth: "0",
        codeBackground: "#E2E2E2",
        codeFontFamily:
          "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace",
        codeFontSize: "13px",
        uiFontFamily:
          "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace",
        frames: {
          shadowColor: "transparent",
        },
      },
    }),
    mdx(),
  ],
  image: {
    responsiveStyles: true,
  },
});
