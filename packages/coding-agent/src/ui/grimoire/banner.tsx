/** @jsxImportSource @oh-my-pi/pi-tui */
import { type Accessor, computed, Index, type JSXNode } from "@oh-my-pi/pi-tui";
import type { StatusLineView } from "../../modes/types";
import { actionKey } from "../keys/hints";
import type { SegLook } from "../status/look";
import { effectiveStatusSettings, segmentView } from "../status/segments";
import { statusSegs } from "../status/status-line";

export const SPIRIT_BANNER_WIDGET = "spirit-banner";

type HeaderRow = SegLook | string;

/** Use the regular status painters, so path, model, quota and hook coloring stay in sync. */
export function GrimoireBanner(props: {
	readonly statusLine: Accessor<StatusLineView | undefined>;
	readonly children: JSXNode;
}): JSXNode {
	const columns = computed(() => {
		const line = props.statusLine();
		if (!line) return undefined;
		const facts = line.facts();
		const settings = line.settings();
		const right: HeaderRow[] = [];
		const seen = new Set<string>();
		let path: SegLook | undefined;
		let model: SegLook | undefined;
		let git: SegLook | undefined;
		let pr: SegLook | undefined;
		for (const seg of statusSegs(settings, facts)) {
			if (seen.has(seg.key)) continue;
			seen.add(seg.key);
			switch (seg.key) {
				case "path":
					path = seg.look;
					break;
				case "model":
					model = seg.look;
					break;
				case "git":
					git = seg.look;
					break;
				case "pr":
					pr = seg.look;
					break;
				case "pi":
					if (facts.focusedAgentId) right.push(seg.look);
					break;
				case "status":
					break;
				default: right.push(seg.look);
			}
		}
		const hooks = settings.showHookStatus !== false ? facts.hooksKeyed : undefined;
		const profile = hooks?.get("para-launch-profile");
		if (profile && !path) path = segmentView("path", facts, effectiveStatusSettings(settings))?.look;
		const left: HeaderRow[] = [];
		if (path) left.push(path);
		if (profile) left.push(profile);
		const liveKey = actionKey("app.live.toggle");
		left.push(liveKey ? `/live · ${liveKey}` : "/live");
		const dictate = hooks?.get("dictate");
		if (dictate) left.push(dictate);
		if (model) left.push(model);
		if (git) left.push(git);
		if (pr) left.push(pr);
		if (hooks) {
			for (const key of ["spirit", "mcp"]) {
				const text = hooks.get(key);
				if (text) right.push(...text.split(" · ").filter(part => !part.startsWith("ctx ") || !seen.has("context_pct")));
			}
		}
		return { left, right };
	});
	return (
		<col role="omp.grimoire.banner">
			<col key="left">
				<Index each={() => columns()?.left ?? []}>{row => <HeaderFact row={row} />}</Index>
			</col>
			<col key="portrait">{props.children}</col>
			<col key="right">
				<Index each={() => columns()?.right ?? []}>{row => <HeaderFact row={row} />}</Index>
			</col>
		</col>
	);
}

function HeaderFact(props: { readonly row: Accessor<HeaderRow> }): JSXNode {
	return (
		<seg
			role="omp.status.grimoire"
			term={(): SegLook => {
				const row = props.row();
				return typeof row === "string" ? { pieces: [{ statuses: [row], s: "muted" }] } : row;
			}}
		/>
	);
}
