# TransferFolio

TransferFolio records original pigment dots on small transfer sheets and their independent print receipts. Detector images, acquisition support and saved findings remain separate.

Open sample T-11 or import registered images. **Pigment transfer ledger** lists native donor dots and the original contact marks for each donor and receiver. It saves the original register and locations for a subsequent print receipt. **Transfer balance receipt** uses that saved original register to read remaining donor dots and print dots from the independent receipt. It reports original values and support, plus ordinary totals. **Native pigment row** checks an actual image position without filling missing measurements. The transfer paper tools inspect surface material directly.

**Transfer paper screen ledger** fits one inking order for a 2×3 ordered screen from three hand-corrected red ink tone samples (stages 1–3). It reads red ink and paper white at six same-direction sites with the original red separation threshold; cells the detector did not measure stay unmeasured and never count as an error. All 720 orders are scored against the original solid cells; when several orders share the minimum error, each tied order's early-printed highlight whites and missing midtone dots are listed so one actual screen can be chosen and saved. The later stages have no originals and are never filled in. The saved finding is one single composite screen plate, not separate per-stage images.

**Transfer paper screen repeat** reopens the saved screen on an independent test-print photo and reads the actual red dots at the same six sites. It first derives every physical ordering constraint from that photo alone; **Verify finding** only accepts a queried site pair when the saved order explains the plate and the photo itself excludes the reverse ordering. Ambiguous pairs and plates the saved order cannot reproduce stay unsigned, and the original three-stage register, actual red dots and measured coverage are retained.

T-11 is procedural. Normal reports document evidence without selecting transfer plans or operating devices. Run docker compose and open http://127.0.0.1:8277/.
