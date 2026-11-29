# TransferFolio

TransferFolio records original pigment dots on small transfer sheets and their independent print receipts. Detector images, acquisition support and saved findings remain separate.

Open sample T-11 or import registered images. **Pigment transfer ledger** lists native donor dots and the original contact marks for each donor and receiver. It saves the original register and locations for a subsequent print receipt. **Transfer balance receipt** uses that saved original register to read remaining donor dots and print dots from the independent receipt. It reports original values and support, plus ordinary totals. **Native pigment row** checks an actual image position without filling missing measurements. The transfer paper tools inspect surface material directly.

T-11 is procedural. Normal reports document evidence without selecting transfer plans or operating devices. Run docker compose and open http://127.0.0.1:8277/.

## Single-sheet 3×3 cutting order and return verification

A transfer paper sheet with nine cells in three rows and three columns is cut
into small cards. **Transfer paper cutting order** takes the first-cell centre,
the horizontal and vertical grid pitches, and the customer-marked adjacent
pairs (each cell belongs to at most one pair). It enumerates every executable
guillotine order: each cut enters and leaves one held piece along grid edges
and splits it into two connected pieces. Straight cuts are free; one
right-angle turn at a grid corner consumes the single available mat.

The report states which original pairs are lost if the mat is saved, whether
the same mat allowance can preserve one more pair, and lists every order. The
adopted order uses the fewest mats and keeps the most pairs within that
allowance; equivalent orders that keep the same number of pairs but preserve
different original pairs are offered separately so the operator can choose.
Saving the finding stores the kept original pairs, the mat limit, the adopted
mat count and every blade position, so a refresh can continue from it.

**Transfer paper cutting repeat** selects the saved order and reads each
internal edge midpoint on the returned pieces laid back in their original
positions. Using the original red-dot threshold, red at a midpoint means the
seam was cut and supported paper white means it is still joined; covered
midpoints are never guessed. The independently counted piece count is checked
against the seam readings. All pieces verify only when every one is a marked
pair or a single, the promised pairs remain joined, counts agree, and the
observed cuts are executable with the adopted mat allowance. A covered edge
with otherwise matching evidence holds for a supplementary photo; a real
conflict (including count-versus-seam disagreement) is rejected and reported.
