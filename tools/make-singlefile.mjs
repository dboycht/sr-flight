// Inline the Vite build into one self-contained HTML file that runs from
// file:// on Windows (inline module script, no external fetches).
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";

const dist = "dist";
const html = readFileSync(`${dist}/index.html`, "utf8");

const scriptMatch = html.match(/<script type="module"[^>]*src="([^"]+)"[^>]*><\/script>/);
const styleMatch = html.match(/<link rel="stylesheet"[^>]*href="([^"]+)"[^>]*>/);
if (!scriptMatch || !styleMatch) {
  throw new Error("unexpected dist/index.html shape");
}

const jsPath = `${dist}/${scriptMatch[1].replace(/^\//, "")}`;
const cssPath = `${dist}/${styleMatch[1].replace(/^\//, "")}`;

let js = readFileSync(jsPath, "utf8");
js = js.replace(/\/\/# sourceMappingURL=.*$/m, "");
js = js.replace(/<\/script/gi, "<\\/script");
const css = readFileSync(cssPath, "utf8");

let out = html.replace(scriptMatch[0], `<script type="module">\n${js}\n</script>`);
out = out.replace(styleMatch[0], `<style>\n${css}\n</style>`);

mkdirSync("out", { recursive: true });
writeFileSync("out/sr-flight.html", out);
console.log(`out/sr-flight.html  ${(out.length / 1024).toFixed(1)} KiB`);