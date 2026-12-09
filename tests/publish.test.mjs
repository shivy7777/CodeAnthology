import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {publish} from "../scripts/publish.mjs";

test("20 releases, one per date, no early/duplicate/backdated/extra releases", () => {
  const source = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "anthology-test-"));
  try {
    fs.cpSync(path.join(source, "queue"), path.join(root, "queue"), {recursive:true});
    fs.copyFileSync(path.join(source, "README.md"), path.join(root, "README.md"));
    fs.writeFileSync(path.join(root, "publish-state.json"),
      JSON.stringify({startDate:"2026-12-09",lastDate:null,published:[]}));
    assert.equal(publish(root, "2026-12-08"), null);
    for (let day=9; day<=28; day++) {
      const date = "2026-12-" + String(day).padStart(2,"0");
      const name = publish(root, date);
      assert.ok(name);
      assert.ok(fs.existsSync(path.join(root,"programs",name,"main.py")));
      assert.equal(publish(root,date),null);
    }
    assert.equal(publish(root,"2026-12-29"),null);
    assert.equal(publish(root,"2026-12-10"),null);
    const state = JSON.parse(fs.readFileSync(path.join(root,"publish-state.json"),"utf8"));
    assert.equal(state.published.length,20);
    assert.equal(fs.readdirSync(path.join(root,"programs")).length,20);
    assert.match(fs.readFileSync(path.join(root,"README.md"),"utf8"),/020 mandelbrot/);
  } finally {
    fs.rmSync(root,{recursive:true,force:true});
  }
});

test("missing index aborts without publishing or changing state", () => {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),"anthology-test-"));
  try {
    fs.mkdirSync(path.join(root,"queue","001_example"),{recursive:true});
    fs.writeFileSync(path.join(root,"README.md"),"broken");
    const state=JSON.stringify({startDate:"2026-12-09",lastDate:null,published:[]});
    fs.writeFileSync(path.join(root,"publish-state.json"),state);
    assert.throws(()=>publish(root,"2026-12-09"),/markers missing/);
    assert.equal(fs.readFileSync(path.join(root,"publish-state.json"),"utf8"),state);
    assert.equal(fs.existsSync(path.join(root,"programs")),false);
  } finally { fs.rmSync(root,{recursive:true,force:true}); }
});

