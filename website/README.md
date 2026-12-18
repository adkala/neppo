# NePPO project page

Source for the project page at <https://www.addikala.com/neppo/>. Pushes to `main` that touch
`website/` are built and deployed to GitHub Pages by `.github/workflows/pages.yml`.

The page content is [`src/paper.mdx`](./src/paper.mdx); figures are in `src/assets/`. The styles in
[`src/styles/global.css`](./src/styles/global.css) follow the design language shared with
addikala.com (DL v1): grey ground, Geist Mono and EB Garamond, blue for the presented method,
orange for flagged failures.

```bash
npm install     # Node 24 or later
npm run dev     # live preview at http://localhost:4321
npm run build   # type-check, then build the static site into ./dist
```
