import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export function publish(root, date) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("Expected YYYY-MM-DD");
  const statePath = path.join(root, "publish-state.json");
  const state = JSON.parse(fs.readFileSync(statePath, "utf8"));
  if (date < state.startDate || (state.lastDate && date <= state.lastDate)) return null;
  const queue = fs.readdirSync(path.join(root, "queue"), {withFileTypes:true})
    .filter(d => d.isDirectory() && /^\d{3}_[a-z_]+$/.test(d.name))
    .map(d => d.name).sort();
  const next = queue.find(name => !state.published.some(p => p.name === name));
  if (!next) return null;
  const destination = path.join(root, "programs", next);
  if (fs.existsSync(destination)) throw new Error("Untracked destination exists: " + next);
  const readmePath = path.join(root, "README.md");
  let readme = fs.readFileSync(readmePath, "utf8");
  if (!readme.includes("<!-- INDEX_START -->") || !readme.includes("<!-- INDEX_END -->")) {
    throw new Error("README index markers missing");
  }
  state.published.push({name:next, date});
  state.lastDate = date;
  const index = state.published.map(p =>
    "- " + p.date + " - [" + p.name.replaceAll("_", " ") + "](programs/" + p.name + "/README.md)"
  ).join("\n");
  readme = readme.replace(/<!-- INDEX_START -->[\s\S]*?<!-- INDEX_END -->/,
    "<!-- INDEX_START -->\n" + index + "\n<!-- INDEX_END -->");
  fs.cpSync(path.join(root, "queue", next), destination, {recursive:true});
  fs.writeFileSync(readmePath, readme);
  fs.writeFileSync(statePath, JSON.stringify(state, null, 2) + "\n");
  return next;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const date = new Intl.DateTimeFormat("en-CA", {
    timeZone:"America/Los_Angeles", year:"numeric", month:"2-digit", day:"2-digit"
  }).format(new Date());
  console.log(publish(root, date) ?? "No release due.");
}

