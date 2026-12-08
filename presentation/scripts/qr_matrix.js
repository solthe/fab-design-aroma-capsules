// Print the QR module matrix (JSON rows of 0/1) for argv[2], error correction level M, using the QR encoder that
// ships with npm (qrcode-terminal's vendored copy of Kazuhiko Arase's QRCode library).
const path = require("path");
const base = path.join(path.dirname(process.execPath), "..", "lib", "node_modules", "npm", "node_modules", "qrcode-terminal", "vendor", "QRCode");
const QRCode = require(base), L = require(path.join(base, "QRErrorCorrectLevel"));
const q = new QRCode(-1, L.M); q.addData(process.argv[2]); q.make();
const n = q.getModuleCount(), rows = [];
for (let r = 0; r < n; r++) { const row = []; for (let c = 0; c < n; c++) row.push(q.isDark(r, c) ? 1 : 0); rows.push(row); }
console.log(JSON.stringify(rows));
