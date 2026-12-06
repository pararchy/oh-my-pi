/** Keep the portrait centered and the left facts contiguous at every width. */
import type { UiNode } from "@oh-my-pi/pi-tui";
import { type Block, defineRolePainter, EMPTY_BLOCK, type PaintContext } from "@oh-my-pi/pi-tui/term/paint";
import { stack } from "@oh-my-pi/pi-tui/term/painters/layout";
import { spaces, truncate, visibleWidth } from "@oh-my-pi/pi-tui/text/width";

const PORTRAIT_WIDTH = 48;
const GAP = 2;
const RESET = "\x1b[0m";

function paintGrimoireBanner(node: UiNode, cx: PaintContext): Block {
	const [left, portrait, right] = node.children();
	if (!left || !portrait || !right) return EMPTY_BLOCK;
	const width = cx.width;
	const side = Math.floor((width - PORTRAIT_WIDTH - GAP * 2) / 2);
	const wide = side >= 24;
	const centerWidth = wide ? width - (side + GAP) * 2 : width;
	const factsWidth = wide ? side : width;
	const leftRows = cx.paint(left, factsWidth).rows;
	const portraitRows = cx.paint(portrait, centerWidth).rows;
	const rightRows = cx.paint(right, factsWidth).rows;
	const budget = cx.height ?? leftRows.length + portraitRows.length + rightRows.length;
	const rows: string[] = [];
	if (wide) {
		const count = Math.min(budget, Math.max(leftRows.length, portraitRows.length, rightRows.length));
		const portraitStart = Math.max(0, portraitRows.length - count);
		for (let row = 0; row < count; row++) {
			const l = truncate(leftRows[row] ?? "", side, "");
			const mid = truncate(portraitRows[portraitStart + row] ?? "", centerWidth, "");
			const r = truncate(rightRows[row] ?? "", side, "");
			rows.push(
				l + RESET + spaces(side + GAP - visibleWidth(l)) +
				mid + RESET + spaces(centerWidth + GAP + side - visibleWidth(mid) - visibleWidth(r)) + r,
			);
		}
	} else {
		// Keep the tail of the art (title and face) on a short screen. Reserve the
		// left column first: nothing goes between the path and the profile.
		const artBudget = Math.max(0, budget - leftRows.length);
		for (let i = Math.max(0, portraitRows.length - artBudget); i < portraitRows.length; i++) {
			rows.push(truncate(portraitRows[i]!, width, ""));
		}
		let nextRight = 0;
		for (const line of leftRows) {
			if (rows.length >= budget) break;
			const l = truncate(line, width);
			const candidate = rightRows[nextRight];
			const r = candidate && truncate(candidate, width);
			const gap = r ? width - visibleWidth(l) - visibleWidth(r) : 0;
			if (r && gap >= GAP) {
				rows.push(l + RESET + spaces(gap) + r);
				nextRight++;
			} else rows.push(l);
		}
		for (; nextRight < rightRows.length && rows.length < budget; nextRight++) {
			const r = truncate(rightRows[nextRight]!, width);
			rows.push(spaces(width - visibleWidth(r)) + r);
		}
	}
	return rows.length > 0 ? { rows } : EMPTY_BLOCK;
}

defineRolePainter("col", "omp.grimoire.banner", paintGrimoireBanner);

defineRolePainter("col", "omp.grimoire.header", (node, cx): Block => {
	const [banner, voiceSlot, attachments] = node.children();
	if (!banner) return EMPTY_BLOCK;
	// Reserve path, profile, and dictate; shrink the portrait before hiding active controls.
	const budget = cx.height ?? Infinity;
	const media = Math.max(0, budget - 3);
	const voice = voiceSlot?.children()[0];
	const voiceBudget = media - (attachments?.children().length ? 1 : 0);
	const controls = voice && voiceBudget > 0 ? cx.paint(voice, cx.width, voiceBudget) : EMPTY_BLOCK;
	const attachmentBudget = media - controls.rows.length;
	const chips = attachments && attachmentBudget > 0 ? cx.paint(attachments, cx.width, attachmentBudget) : EMPTY_BLOCK;
	return stack([cx.paint(banner, cx.width, budget - controls.rows.length - chips.rows.length), controls, chips], 0);
});
