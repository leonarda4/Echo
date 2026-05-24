import { writeFile } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");
const require = createRequire(import.meta.url);
const esbuild = require(path.resolve(
  repoRoot,
  "..",
  "The noise lab",
  "node_modules",
  "esbuild",
));

const entryPath = path.resolve(__dirname, "live_screen_client.tsx");
const outputPath = path.resolve(__dirname, "live_screen.html");
const placeholder = "__LIVE_SCREEN_BUNDLE__";
const shell = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Echo Live Screen</title>
  <style>
    html, body {
      margin: 0;
      width: 100%;
      height: 100%;
      background: #050505;
    }
    #echo-screen-error {
      position: fixed;
      left: 16px;
      right: 16px;
      bottom: 16px;
      z-index: 99999;
      display: none;
      padding: 12px 14px;
      border: 1px solid rgba(255, 120, 120, 0.45);
      background: rgba(20, 5, 5, 0.92);
      color: #ffd7d7;
      border-radius: 12px;
      font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
  <div id="root"></div>
  <pre id="echo-screen-error"></pre>
  <script>
  (function () {
    var node = document.getElementById("echo-screen-error");
    function show(message) {
      if (!node) return;
      node.style.display = "block";
      node.textContent = String(message);
    }
    window.addEventListener("error", function (event) {
      var message = event.error && event.error.stack ? event.error.stack : (event.message || "Unknown error");
      show(message);
    });
    window.addEventListener("unhandledrejection", function (event) {
      var reason = event.reason && event.reason.stack ? event.reason.stack : (event.reason || "Unhandled promise rejection");
      show(reason);
    });
  })();

${placeholder}
  </script>
</body>
</html>
`;

const bundle = await esbuild.build({
  entryPoints: [entryPath],
  bundle: true,
  format: "iife",
  jsx: "automatic",
  jsxImportSource: "react",
  loader: {
    ".json": "json",
  },
  minify: true,
  nodePaths: [
    path.resolve(repoRoot, "..", "The noise lab", "node_modules"),
    path.resolve(repoRoot, "..", "Atmospheric Soundscapes", "node_modules"),
  ],
  platform: "browser",
  target: ["es2020"],
  write: false,
});

const javascript = bundle.outputFiles[0].text.replaceAll("</script>", "<\\/script>");
await writeFile(
  outputPath,
  shell.replace(placeholder, () => javascript),
  "utf8",
);
