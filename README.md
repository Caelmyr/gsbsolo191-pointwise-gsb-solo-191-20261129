# TransferFolio

TransferFolio records original pigment dots on small transfer sheets and their independent print receipts. Detector images, acquisition support and saved findings remain separate.

Open sample T-11 or import registered images. **Pigment transfer ledger** lists native donor dots and the original contact marks for each donor and receiver. It saves the original register and locations for a subsequent print receipt. **Transfer balance receipt** uses that saved original register to read remaining donor dots and print dots from the independent receipt. It reports original values and support, plus ordinary totals. **Native pigment row** checks an actual image position without filling missing measurements. The transfer paper tools inspect surface material directly.

T-11 is procedural. Normal reports document evidence without selecting transfer plans or operating devices. Run docker compose and open http://127.0.0.1:8277/.

## Two-ink spot-colour reprints (T-19 sample)

**Transfer paper spot-colour ledger** opens the work card photographed under the
workshop standard viewing booth plus one or two loan-gallery booths. Each card
holds five swatches per booth: paper white, solid X, solid Y, the solid X+Y
overprint and the legacy museum colour. Cell coordinates come from the work
card; representative cells reuse the *Native transfer paper color cells*
grid convention, and a whole unmeasured cell stays missing rather than borrowing
a substitute colour.

The two separations are independent stochastic screens. For one coverage pair
`(fx, fy)` the sheet splits into four grounds with shares
`(1-fx)(1-fy)`, `fx(1-fy)`, `(1-fx)fy` and `fx fy`. The finished colour is their
area-weighted mixture in linear light, converted back to camera sRGB codes and
compared channel by channel with the same-booth legacy swatch on the work-card
half-code quantisation grid; the tolerance counts code indices, so boundary
differences still qualify. The ledger reports every booth's continuous feasible
coverage region, a recommended pair and the per-channel drift of any booth that
cannot be promised. A card whose own standard booth cannot match its legacy
colour is marked unusable and cannot be opened as a ticket or verified.

**Transfer paper spot-colour repeat** reselects the saved ticket against the
return sheets. The return only carries a finished colour patch and an X-only
control strip; the four measured ink grounds travel inside the saved ticket.
The strip pins down the actual X coverage independently of the finished patch.
A finding is verifiable only when one achievable coverage pair explains both
return patches under the standard booth and every captured promised loan booth.
The three blocked outcomes are reported separately: confirmed colour drift,
incomplete evidence, and a patch/strip pair that cannot belong to one print run.
An alternative achievable coverage pair is accepted when it explains the return.
