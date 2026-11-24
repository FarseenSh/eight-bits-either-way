// Real zod validation errors. Reads [{bound, value}, ...] on stdin, writes the verbatim
// message zod produces for each. No reconstruction: this is the string a TypeScript MCP
// server actually hands back through the SDK.
const { z } = require("zod");
let buf = "";
process.stdin.on("data", d => (buf += d));
process.stdin.on("end", () => {
  const out = JSON.parse(buf).map(({ bound, value }) => {
    const schema = z.object({ amount: z.number().max(bound) });
    const r = schema.safeParse({ amount: value });
    if (r.success) return { ok: true, msg: "<<ALLOWED>>" };
    return { ok: false, msg: r.error.issues.map(i => i.message).join("; ") };
  });
  process.stdout.write(JSON.stringify(out));
});
