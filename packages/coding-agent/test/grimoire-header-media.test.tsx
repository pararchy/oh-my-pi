/** @jsxImportSource @oh-my-pi/pi-tui */
import { expect, test, vi } from "bun:test";
import { join } from "node:path";
import { settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { LocalLiveSessionController } from "@oh-my-pi/pi-coding-agent/live/local-controller";
import { cfgLiveEngine } from "@oh-my-pi/pi-coding-agent/live/settings";
import * as clipboard from "@oh-my-pi/pi-coding-agent/utils/clipboard";
import { createModeHarness, type ModeHarness } from "./helpers/tcodingagen19";

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==", "base64");
const rowOf = (rows: readonly string[], label: string) => rows.findIndex(row => row.includes(label));

test("Grimoire pins draft media and live controls through scroll, resize and call teardown", async () => {
	const previous = process.env.PARA_OMP_LAYOUT;
	process.env.PARA_OMP_LAYOUT = "top";
	let h: ModeHarness | undefined;
	try {
		vi.spyOn(clipboard, "readImageFromClipboard").mockResolvedValue({ data: png, mimeType: "image/png" });
		vi.spyOn(clipboard, "readTextFromClipboard").mockResolvedValue("");
		h = await createModeHarness({
			terminal: { columns: 132, rows: 32 },
			session: () => ({ settings }),
			setup: () => cfgLiveEngine.override(settings, "local"),
		});
		const { mode, term } = h;
		await mode.init({ suppressWelcomeIntro: true });
		mode.setHookStatus("para-launch-profile", "Housekeeping");
		await term.waitFor(rows => rowOf(rows, "Housekeeping") >= 0);
		const checkVoiceHint = (rows: readonly string[]) => {
			const profile = rowOf(rows, "Housekeeping");
			const shortcut = rowOf(rows, "/live");
			expect(profile).toBeGreaterThan(0);
			expect(shortcut).toBe(profile + 1);
			expect(rows[shortcut]).toMatch(/^\/live · /);
		};
		checkVoiceHint(term.screen());
		mode.setHookStatus("dictate", "● ▁▃ listening…");
		await term.waitFor(rows => rowOf(rows, "listening…") === rowOf(rows, "/live") + 1);
		mode.setHookStatus("dictate", undefined);

		for (let i = 0; i < 48; i++) term.frame.shell.transcript.append(() => <text text={`chat message ${i}`} />);
		term.type("draft kept after call");
		await term.waitFor(rows => rowOf(rows, "draft kept after call") >= 0);
		expect(await mode.handleImagePaste()).toBe(true);
		const file = join(h.dir, "screenshot.png");
		await Bun.write(file, png);
		await mode.handleImagePathPaste(file);
		await term.waitFor(rows => rowOf(rows, "#2") < rowOf(rows, "chat message") && rowOf(rows, "#2") >= 0);
		const checkPreview = (rows: readonly string[]) => {
			const preview = rowOf(rows, "#1");
			const chat = rowOf(rows, "chat message");
			const draft = rowOf(rows, "draft kept after call");
			expect(preview).toBeGreaterThan(rowOf(rows, "/live"));
			expect(preview).toBeLessThan(chat);
			expect(chat).toBeLessThan(draft);
			expect(rowOf(rows, "#2")).toBe(preview);
			expect(rows.filter((row, index) => index !== draft && row.includes("#1"))).toHaveLength(1);
		};
		checkPreview(term.screen());
		term.resize(64, 24);
		await term.waitFor(rows => rowOf(rows, "draft kept after call") >= 0 && rowOf(rows, "#2") >= 0);
		term.press("pageup");
		await term.waitFor(rows => rowOf(rows, "chat message 47") === -1 && rowOf(rows, "draft kept after call") >= 0);
		checkVoiceHint(term.screen());
		checkPreview(term.screen());

		vi.spyOn(LocalLiveSessionController.prototype, "start").mockResolvedValue();
		term.press("ctrl+l");
		await term.waitFor(rows => rowOf(rows, "connecting") >= 0);
		let rows = term.screen();
		expect(rowOf(rows, "connecting")).toBeLessThan(rowOf(rows, "chat message"));
		expect(rowOf(rows, "Attachments:")).toBeGreaterThan(rowOf(rows, "connecting"));
		expect(rowOf(rows, "Attachments:")).toBeLessThan(rowOf(rows, "chat message"));
		term.press("space");
		await term.waitFor(view => rowOf(view, "muted") >= 0);
		term.press("ctrl+l");
		await term.waitFor(view => rowOf(view, "draft kept after call") >= 0);
		rows = term.screen();
		expect(rowOf(rows, "muted")).toBe(-1);
		checkPreview(rows);
		term.frame.composer.setText("");
		await term.waitFor(view => rowOf(view, "#1") === -1);

		term.frame.dictation.set("recording");
		await term.waitFor(view => rowOf(view, "Recording · Stop") >= 0);
		rows = term.screen();
		expect(rowOf(rows, "Recording · Stop")).toBeLessThan(rowOf(rows, "chat message"));
		term.frame.dictation.set("transcribing");
		await term.waitFor(view => rowOf(view, "Transcribing") >= 0);
		expect(rowOf(term.screen(), "Transcribing")).toBeLessThan(rowOf(term.screen(), "chat message"));
	} finally {
		await h?.dispose();
		vi.restoreAllMocks();
		if (previous === undefined) delete process.env.PARA_OMP_LAYOUT;
		else process.env.PARA_OMP_LAYOUT = previous;
	}
});
