import { createHash } from "node:crypto";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { errorMessage, getTinyModelsCacheDir } from "@oh-my-pi/pi-utils";
import type {
	AutomaticSpeechRecognitionOutput,
	AutomaticSpeechRecognitionPipeline,
	ProgressInfo,
} from "../subprocess/transformers-types";
import {
	errorText,
	loadTransformersRuntime,
	MemoizedRuntime,
	replayCachedReady,
	sendLog,
	sendProgress,
	TRANSFORMERS_VERSION,
} from "../subprocess/worker-runtime";
import { resolveTinyModelDevicePreference, type TinyModelDevice, tinyModelDeviceLoadOrder } from "../tiny/device";
import { resolveTinyModelDtypeOverride, type TinyModelDtype } from "../tiny/dtype";
import { runFramedStdioWorker } from "../daemon/modules/speech-frames";
import type { SttTransport, SttWorkerInbound, SttWorkerOutbound } from "./asr-protocol";
import { type EndpointerEvent, StreamEndpointer } from "./endpointer";
import {
	getSttModelSpec,
	type SherpaSttModelSpec,
	type SttModel,
	type SttModelKey,
	type TransformersSttModelSpec,
} from "./models";
import {
	loadSherpaRuntime,
	SHERPA_PACKAGE,
	SHERPA_VERSION,
	type SherpaOfflineRecognizer,
	type SherpaOnlineRecognizer,
	type SherpaOnlineStream,
	type SherpaRuntime,
	type SherpaVad,
	type SherpaVadConfig,
} from "./sherpa-runtime";

const ASR_TASK = "automatic-speech-recognition";
// Whisper long-form decoding: split into 30s windows with 5s overlap so audio of
// any length transcribes without exceeding the 30s receptive field.
const CHUNK_LENGTH_S = 30;
const STRIDE_LENGTH_S = 5;
// The client always resamples to 16 kHz mono float32 before sending; sherpa-onnx
// is told the true input rate (it resamples internally to its feature config).
const ASR_SAMPLE_RATE = 16_000;
const ONLINE_TERMINAL_PADDING = new Float32Array(ASR_SAMPLE_RATE * 0.6);
// Hub origin for raw sherpa-onnx model files (encoder/decoder/joiner/tokens).
const HF_RESOLVE_BASE = "https://huggingface.co";
// Coalesce download progress so streaming a multi-hundred-MB model file doesn't
// flood the IPC channel with one event per chunk.
const PROGRESS_EMIT_BYTES = 4_000_000;
// Silero VAD (MIT, ~2 MB) splits live audio into utterances for the non-streaming models.
const SILERO_VAD_REPO = "istupakov/silero-vad-onnx";
const SILERO_VAD_FILE = "silero_vad.onnx";
// Speech probability gate, 0.5 s of silence ends an utterance, and utterances
// stay within the ~30 s the transducers and Whisper windows are trained on.
const SILERO_VAD_SETTINGS = {
	threshold: 0.5,
	minSilenceDuration: 0.5,
	minSpeechDuration: 0.25,
	windowSize: 512,
	maxSpeechDuration: 20,
} as const;
// Grimoire's speaker activity detector uses pinned Silero v5 weights. It
// tracks raw mic input separately from the upstream transcription endpointer.
const VAD_MODEL_FILENAME = "silero_vad.onnx";
const VAD_MODEL_URL = `https://raw.githubusercontent.com/snakers4/silero-vad/v5.0/files/${VAD_MODEL_FILENAME}`;
const VAD_MODEL_SHA256 = "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396";
// Seconds of audio retained inside the native detector so finalized segments
// can be drained; far above `maxSpeechDuration`.
const VAD_BUFFER_SECONDS = 60;

const sttModelDevicePreference = resolveTinyModelDevicePreference();
const sttModelDtypeOverride = resolveTinyModelDtypeOverride();

/**
 * Subset of the transformers.js ASR call options we set. The index signature
 * mirrors `GenerationFunctionParameters` so this is assignable to the pipeline's
 * `Partial<AutomaticSpeechRecognitionConfig>` param (not re-exported from the
 * package root, so we model only what we pass).
 */
interface AsrCallOptions {
	chunk_length_s: number;
	stride_length_s: number;
	return_timestamps: boolean;
	task?: string;
	language?: string;
	[key: string]: unknown;
}

interface TransformersRuntime {
	env: {
		cacheDir?: string;
		allowLocalModels?: boolean;
		logLevel?: unknown;
	};
	LogLevel: {
		ERROR: unknown;
	};
	pipeline: (
		task: typeof ASR_TASK,
		model: string,
		options: {
			device: TinyModelDevice;
			dtype: TinyModelDtype;
			progress_callback: (info: ProgressInfo) => void;
		},
	) => Promise<AutomaticSpeechRecognitionPipeline>;
}

/** A warm model plus the engine that loaded it; cached per tier key. */
type LoadedModel =
	| { engine: "transformers"; pipeline: AutomaticSpeechRecognitionPipeline }
	| { engine: "sherpa"; mode: "offline"; recognizer: SherpaOfflineRecognizer }
	| { engine: "sherpa"; mode: "online"; recognizer: SherpaOnlineRecognizer };

const models = new Map<SttModelKey, Promise<LoadedModel>>();
// Serialize all model inference on a single chain: the recognizers are not
// guaranteed reentrant and there is one CPU-bound model per tier. Batch
// transcribes and live-stream segment/partial decodes share this lock.
let modelLock = Promise.resolve();
function runOnModel<T>(work: () => Promise<T>): Promise<T> {
	const run = modelLock.then(work, work);
	modelLock = run.then(
		() => undefined,
		() => undefined,
	);
	return run;
}
const transformersRuntime = new MemoizedRuntime<TransformersRuntime>();
const sherpaRuntime = new MemoizedRuntime<SherpaRuntime>();

function getSttRuntimeDir(): string {
	const key = TRANSFORMERS_VERSION.replace(/[^A-Za-z0-9._-]/g, "_");
	return path.join(path.dirname(getTinyModelsCacheDir()), "stt-runtime", `transformers-${key}`);
}

async function loadPipelineOnDevice(
	transformers: TransformersRuntime,
	spec: TransformersSttModelSpec,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
	device: TinyModelDevice,
): Promise<AutomaticSpeechRecognitionPipeline> {
	return transformers.pipeline(ASR_TASK, spec.repo, {
		device,
		dtype: sttModelDtypeOverride ?? spec.dtype,
		progress_callback: info => sendProgress(transport, requestId, modelKey, info),
	});
}

async function loadPipelineWithDeviceFallback(
	transformers: TransformersRuntime,
	spec: TransformersSttModelSpec,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<{ pipeline: AutomaticSpeechRecognitionPipeline; device: TinyModelDevice }> {
	const devices = tinyModelDeviceLoadOrder(sttModelDevicePreference);
	if (devices[0] !== sttModelDevicePreference.device) {
		sendLog(transport, "warn", "stt: requested device is unsafe in the worker; using CPU", {
			modelKey,
			repo: spec.repo,
			requestedDevice: sttModelDevicePreference.device,
			device: devices[0],
		});
	}
	for (let i = 0; i < devices.length; i += 1) {
		const device = devices[i]!;
		try {
			return {
				pipeline: await loadPipelineOnDevice(transformers, spec, modelKey, transport, requestId, device),
				device,
			};
		} catch (error) {
			if (i === devices.length - 1) throw error;
			const fallbackDevice = devices[i + 1]!;
			sendLog(transport, "warn", "stt: accelerated device failed; falling back", {
				modelKey,
				repo: spec.repo,
				device,
				fallbackDevice,
				error: errorMessage(error),
			});
			transport.send({
				type: "device_fallback",
				id: requestId,
				modelKey,
				device,
				fallbackDevice,
				error: errorMessage(error),
			});
		}
	}
	throw new Error("No stt model devices configured");
}

async function loadTransformersModel(
	spec: TransformersSttModelSpec,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<LoadedModel> {
	const transformers = await loadTransformersRuntime(
		transformersRuntime,
		transport,
		requestId,
		modelKey,
		getSttRuntimeDir,
	);
	const startedAt = performance.now();
	const { pipeline, device } = await loadPipelineWithDeviceFallback(
		transformers,
		spec,
		modelKey,
		transport,
		requestId,
	);
	sendLog(transport, "debug", "stt: local model loaded", {
		modelKey,
		repo: spec.repo,
		engine: "transformers",
		device,
		requestedDevice: sttModelDevicePreference.device,
		dtype: sttModelDtypeOverride ?? spec.dtype,
		elapsedMs: Math.round(performance.now() - startedAt),
	});
	return { engine: "transformers", pipeline };
}

/**
 * Stream a single sherpa-onnx model file from the Hub into the cache, writing to
 * a `.part` sidecar and renaming on completion so an interrupted fetch never
 * reads as cached. Emits coalesced per-file progress for the aggregating client.
 */
async function downloadSherpaFile(
	repo: string,
	filename: string,
	dest: string,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<void> {
	const url = `${HF_RESOLVE_BASE}/${repo}/resolve/main/${filename}`;
	await downloadModelFile(url, dest, modelKey, transport, requestId, `${repo}/${filename}`, filename);
}

/**
 * Stream a model file into the cache, writing to a `.part` sidecar and renaming
 * on completion so an interrupted fetch never reads as cached. Emits coalesced
 * progress for the aggregating client; when `sha256` is given the sidecar
 * must pass verification before it is published to the cache.
 */
async function downloadModelFile(
	url: string,
	dest: string,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
	name: string,
	filename: string,
	sha256?: string,
): Promise<void> {
	const response = await fetch(url, { redirect: "follow" });
	if (!response.ok || !response.body) {
		throw new Error(`Failed to download ${filename} (${name}): HTTP ${response.status}`);
	}
	const total = Number(response.headers.get("content-length") ?? 0);
	transport.send({
		type: "progress",
		id: requestId,
		event: { modelKey, status: "download", name, file: filename },
	});
	const part = `${dest}.part`;
	const handle = await fs.open(part, "w");
	let loaded = 0;
	let lastEmitted = 0;
	const reader = response.body.getReader();
	try {
		for (;;) {
			const { done, value } = await reader.read();
			if (done) break;
			if (!value) continue;
			await handle.write(value);
			loaded += value.byteLength;
			if (loaded - lastEmitted >= PROGRESS_EMIT_BYTES || (total > 0 && loaded >= total)) {
				lastEmitted = loaded;
				transport.send({
					type: "progress",
					id: requestId,
					event: { modelKey, status: "progress", name, file: filename, loaded, total: total || loaded },
				});
			}
		}
	} finally {
		await handle.close();
	}
	if (sha256) {
		const digest = createHash("sha256").update(await fs.readFile(part)).digest("hex");
		if (digest !== sha256) {
			await fs.unlink(part).catch(() => {});
			throw new Error(`Downloaded ${filename} failed sha256 verification (${digest})`);
		}
	}
	await fs.rename(part, dest);
}

/**
 * Ensure the pinned Silero model is present and share the fetch between calls.
 * A failed fetch can be retried; concurrent requests never share a writer.
 */
let activityVadModel: Promise<string> | undefined;
function ensureActivityVadModel(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<string> {
	if (!activityVadModel) {
		const pending = ensureVadModelFile(modelKey, transport, requestId);
		pending.catch(() => {
			if (activityVadModel === pending) activityVadModel = undefined;
		});
		activityVadModel = pending;
	}
	return activityVadModel;
}

async function ensureVadModelFile(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<string> {
	const dir = path.join(getTinyModelsCacheDir(), "snakers4/silero-vad");
	await fs.mkdir(dir, { recursive: true });
	const dest = path.join(dir, VAD_MODEL_FILENAME);
	const present = await fs
		.stat(dest)
		.then(stats => stats.size > 0)
		.catch(() => false);
	if (!present) {
		await downloadModelFile(
			VAD_MODEL_URL,
			dest,
			modelKey,
			transport,
			requestId,
			`snakers4/silero-vad/${VAD_MODEL_FILENAME}`,
			VAD_MODEL_FILENAME,
			VAD_MODEL_SHA256,
		);
	}
	return dest;
}

/**
 * Load the native detector for one session. Model file verification and the
 * shared runtime install are reused across sessions via the module caches.
 */
async function createVad(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<SherpaVad> {
	const [runtime, modelPath] = await Promise.all([
		loadSherpa(modelKey, transport, requestId),
		ensureActivityVadModel(modelKey, transport, requestId),
	]);
	return new runtime.Vad(
		{
			sileroVad: {
				model: modelPath,
				threshold: 0.5,
				minSpeechDuration: 0.25,
				minSilenceDuration: 0.5,
				maxSpeechDuration: 15,
				windowSize: 512,
			},
			sampleRate: ASR_SAMPLE_RATE,
			numThreads: 1,
			provider: "cpu",
			debug: 0,
		},
		VAD_BUFFER_SECONDS,
	);
}

/**
 * Ensure all sherpa-onnx model files for a tier are present in the cache,
 * downloading any that are missing, and return their absolute paths.
 */
async function ensureSherpaModelFiles(
	spec: SherpaSttModelSpec,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<{ encoder: string; decoder: string; joiner: string; tokens: string }> {
	const dir = path.join(getTinyModelsCacheDir(), spec.repo);
	await fs.mkdir(dir, { recursive: true });
	const resolved = {} as { encoder: string; decoder: string; joiner: string; tokens: string };
	for (const role in spec.files) {
		const key = role as keyof typeof spec.files;
		resolved[key] = await ensureHubFile(spec.repo, dir, spec.files[key], modelKey, transport, requestId);
	}
	for (const filename of spec.externalData) {
		await ensureHubFile(spec.repo, dir, filename, modelKey, transport, requestId);
	}
	return resolved;
}

/** Cache path of one Hub file in `dir`, downloading it first when missing or empty. */
async function ensureHubFile(
	repo: string,
	dir: string,
	filename: string,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<string> {
	const dest = path.join(dir, filename);
	const present = await fs
		.stat(dest)
		.then(stats => stats.size > 0)
		.catch(() => false);
	if (!present) await downloadSherpaFile(repo, filename, dest, modelKey, transport, requestId);
	return dest;
}

// One VAD fetch per process: the model prefetch and a session start may both ask
// for it, and two concurrent downloads would share one `.part` file.
let vadModel: Promise<string> | undefined;
function ensureVadModel(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<string> {
	if (!vadModel) {
		const dir = path.join(getTinyModelsCacheDir(), SILERO_VAD_REPO);
		const pending = fs
			.mkdir(dir, { recursive: true })
			.then(() => ensureHubFile(SILERO_VAD_REPO, dir, SILERO_VAD_FILE, modelKey, transport, requestId));
		pending.catch(() => {
			if (vadModel === pending) vadModel = undefined;
		});
		vadModel = pending;
	}
	return vadModel;
}

function loadSherpa(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<SherpaRuntime> {
	return sherpaRuntime.load(() =>
		loadSherpaRuntime(phase =>
			transport.send({
				type: "progress",
				id: requestId,
				event: { modelKey, status: phase, name: `${SHERPA_PACKAGE}@${SHERPA_VERSION}` },
			}),
		),
	);
}

/** Whether a model decodes whole utterances and so needs the VAD endpointer for live sessions. */
function needsEndpointer(spec: SttModel): boolean {
	return !(spec.engine === "sherpa" && spec.mode === "online");
}

/** A Silero-VAD-driven endpointer for one live session (the detector holds per-stream state). */
async function createEndpointer(
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<StreamEndpointer> {
	const [runtime, model] = await Promise.all([
		loadSherpa(modelKey, transport, requestId),
		ensureVadModel(modelKey, transport, requestId),
	]);
	const config: SherpaVadConfig = {
		sileroVad: { model, ...SILERO_VAD_SETTINGS },
		sampleRate: ASR_SAMPLE_RATE,
		numThreads: 1,
		provider: "cpu",
		debug: 0,
	};
	return new StreamEndpointer(new runtime.Vad(config, VAD_BUFFER_SECONDS));
}

async function loadSherpaModel(
	spec: SherpaSttModelSpec,
	modelKey: SttModelKey,
	transport: SttTransport,
	requestId: string,
): Promise<LoadedModel> {
	const runtime = await loadSherpa(modelKey, transport, requestId);
	const files = await ensureSherpaModelFiles(spec, modelKey, transport, requestId);
	const startedAt = performance.now();
	const numThreads = Math.max(1, Math.min(4, os.availableParallelism()));
	const config = {
		modelConfig: {
			transducer: { encoder: files.encoder, decoder: files.decoder, joiner: files.joiner },
			tokens: files.tokens,
			modelType: spec.modelType,
			numThreads,
			provider: "cpu",
			debug: 0,
		},
		decodingMethod: "greedy_search",
	};
	const model: LoadedModel =
		spec.mode === "online"
			? {
					engine: "sherpa",
					mode: "online",
					recognizer: new runtime.OnlineRecognizer({ ...config, enableEndpoint: true }),
				}
			: { engine: "sherpa", mode: "offline", recognizer: await runtime.OfflineRecognizer.createAsync(config) };
	sendLog(transport, "debug", "stt: local model loaded", {
		modelKey,
		repo: spec.repo,
		engine: "sherpa",
		provider: "cpu",
		numThreads,
		elapsedMs: Math.round(performance.now() - startedAt),
	});
	return model;
}

async function loadModel(modelKey: SttModelKey, transport: SttTransport, requestId: string): Promise<LoadedModel> {
	const spec = getSttModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown stt model: ${modelKey}`);
	const cached = replayCachedReady(models, modelKey, transport, requestId, ASR_TASK, spec.repo);
	if (cached) return cached;

	const loading = Promise.all([
		spec.engine === "sherpa"
			? loadSherpaModel(spec, modelKey, transport, requestId)
			: loadTransformersModel(spec, modelKey, transport, requestId),
		// Prefetch the live-session VAD with the model so the first recording never waits on it.
		needsEndpointer(spec) && ensureVadModel(modelKey, transport, requestId),
	]);
	const loaded = loading.then(
		([model]) => {
			transport.send({
				type: "progress",
				id: requestId,
				event: { modelKey, status: "ready", task: ASR_TASK, model: spec.repo },
			});
			return model;
		},
		error => {
			models.delete(modelKey);
			throw error;
		},
	);
	models.set(modelKey, loaded);
	return loaded;
}

async function decodeSegment(
	model: LoadedModel,
	spec: SttModel,
	audio: Float32Array,
	language: string | undefined,
): Promise<string> {
	if (model.engine === "sherpa") {
		if (model.mode === "online") {
			const stream = model.recognizer.createStream();
			stream.acceptWaveform({ samples: audio, sampleRate: ASR_SAMPLE_RATE });
			stream.acceptWaveform({ samples: ONLINE_TERMINAL_PADDING, sampleRate: ASR_SAMPLE_RATE });
			stream.inputFinished();
			while (model.recognizer.isReady(stream)) model.recognizer.decode(stream);
			return model.recognizer.getResult(stream).text.trim();
		}
		const stream = model.recognizer.createStream();
		stream.acceptWaveform({ samples: audio, sampleRate: ASR_SAMPLE_RATE });
		const result = await model.recognizer.decodeAsync(stream);
		return (result.text ?? "").trim();
	}
	const options: AsrCallOptions = {
		chunk_length_s: CHUNK_LENGTH_S,
		stride_length_s: STRIDE_LENGTH_S,
		return_timestamps: false,
	};
	// English-only Whisper checkpoints reject `language`/`task`; multilingual ones
	// take the configured source language (auto-detected when omitted).
	if (!spec.englishOnly) {
		options.task = "transcribe";
		if (language) options.language = language;
	}
	const output = (await model.pipeline(audio, options)) as AutomaticSpeechRecognitionOutput;
	return (output.text ?? "").trim();
}

async function transcribeAudio(
	transport: SttTransport,
	requestId: string,
	modelKey: SttModelKey,
	audio: Float32Array,
	language: string | undefined,
): Promise<string> {
	const spec = getSttModelSpec(modelKey);
	if (!spec) throw new Error(`Unknown stt model: ${modelKey}`);
	const model = await loadModel(modelKey, transport, requestId);
	return runOnModel(() => decodeSegment(model, spec, audio, language));
}

async function handleBatchRequest(
	transport: SttTransport,
	request: Extract<SttWorkerInbound, { type: "transcribe" | "download" | "vad_prepare" }>,
): Promise<void> {
	try {
		if (request.type === "download") {
			await loadModel(request.modelKey, transport, request.id);
			transport.send({ type: "downloaded", id: request.id });
			return;
		}
		if (request.type === "vad_prepare") {
			const vad = await createVad(request.modelKey, transport, request.id);
			vad.clear();
			transport.send({ type: "vad_ready", id: request.id });
			return;
		}
		const text = await transcribeAudio(transport, request.id, request.modelKey, request.audio, request.language);
		transport.send({ type: "transcription", id: request.id, text });
	} catch (error) {
		transport.send({ type: "error", id: request.id, error: errorText(error) });
	}
}

// ── Live streaming sessions ─────────────────────────────────────────

/** State for one in-flight native-online or endpointer-driven streaming session. */
interface StreamingSession {
	id: string;
	spec: SttModel;
	language: string | undefined;
	model: Promise<LoadedModel>;
	/** VAD endpointer for utterance models; native-online models endpoint themselves. */
	endpointer: Promise<StreamEndpointer> | undefined;
	/** Captured audio not yet consumed by the online stream or the endpointer. */
	audioQueue: Float32Array[];
	onlineStream?: SherpaOnlineStream;
	lastPartial: string;
	/** Finalized segments awaiting decode, in order. */
	segmentQueue: Float32Array[];
	/** Latest in-progress segment audio awaiting a volatile partial decode (coalesced). */
	pendingPartial: Float32Array | null;
	/** Committed segment transcripts, joined for the final result. */
	committed: string[];
	segmentIndex: number;
	pumping: boolean;
	cancelled: boolean;
	ended: boolean;
	/** The endpointer released its trailing utterance after Stop. */
	flushed: boolean;
	/** Speaker activity follows the ungated mic, not the recognizer's input. */
	activity?: {
		vad?: SherpaVad;
		queued: Float32Array[];
		active: boolean;
	};
}

const sessions = new Map<string, StreamingSession>();

function startStreamingSession(
	transport: SttTransport,
	request: Extract<SttWorkerInbound, { type: "stream_start" }>,
): void {
	const spec = getSttModelSpec(request.modelKey);
	if (!spec) {
		transport.send({ type: "error", id: request.id, error: `Unknown stt model: ${request.modelKey}` });
		return;
	}
	// Defer loading until the session is registered; filter download callbacks too.
	const sessionTransport: SttTransport = {
		...transport,
		send: message => {
			if (!session.cancelled) transport.send(message);
		},
	};
	const session: StreamingSession = {
		id: request.id,
		spec,
		language: request.language,
		model: Promise.resolve().then(() => loadModel(request.modelKey, sessionTransport, request.id)),
		endpointer: needsEndpointer(spec)
			? Promise.resolve().then(() => createEndpointer(request.modelKey, sessionTransport, request.id))
			: undefined,
		audioQueue: [],
		lastPartial: "",
		segmentQueue: [],
		pendingPartial: null,
		committed: [],
		segmentIndex: 0,
		pumping: false,
		cancelled: false,
		ended: false,
		flushed: false,
	};
	sessions.set(request.id, session);
	if (request.speechDetection === "silero") {
		const activity = { queued: [], active: false } satisfies NonNullable<StreamingSession["activity"]>;
		session.activity = activity;
		void startActivityDetector(session, sessionTransport, request.modelKey, activity);
	}
	// Observe load failures even if no audio arrives (or startup is cancelled).
	void pumpSession(session, transport);
}

async function startActivityDetector(
	session: StreamingSession,
	transport: SttTransport,
	modelKey: SttModelKey,
	activity: NonNullable<StreamingSession["activity"]>,
): Promise<void> {
	try {
		const vad = await createVad(modelKey, transport, session.id);
		if (session.activity !== activity) {
			vad.clear();
			return;
		}
		activity.vad = vad;
		transport.send({ type: "detector", id: session.id, detector: "silero" });
		for (const audio of activity.queued) feedActivity(session, transport, audio);
		activity.queued.length = 0;
	} catch (error) {
		if (session.activity !== activity) return;
		fallbackActivity(session, transport, error);
	}
}

/** Detector inference is independent of the serialized ASR decode queue. */
function feedActivity(session: StreamingSession, transport: SttTransport, audio: Float32Array): void {
	const activity = session.activity;
	if (!activity) return;
	const vad = activity.vad;
	if (!vad) {
		activity.queued.push(audio);
		return;
	}
	try {
		vad.acceptWaveform(audio);
		while (!vad.isEmpty()) vad.pop();
		const active = vad.isDetected();
		if (active === activity.active) return;
		activity.active = active;
		transport.send({ type: "speech_activity", id: session.id, active });
	} catch (error) {
		fallbackActivity(session, transport, error);
	}
}

function fallbackActivity(session: StreamingSession, transport: SttTransport, error: unknown): void {
	closeActivity(session, transport);
	sendLog(transport, "warn", "stt: neural speech detector unavailable", { error: errorMessage(error) });
	transport.send({ type: "detector", id: session.id, detector: "energy" });
}

/** Close the speech edge before the terminal message unregisters the client stream. */
function closeActivity(session: StreamingSession, transport: SttTransport): void {
	const activity = session.activity;
	if (!activity) return;
	session.activity = undefined;
	activity.queued.length = 0;
	activity.vad?.clear();
	if (activity.active) transport.send({ type: "speech_activity", id: session.id, active: false });
}

function ingestStreamEvents(session: StreamingSession, events: EndpointerEvent[]): void {
	for (const event of events) {
		if (event.kind === "segment") {
			session.pendingPartial = null;
			session.segmentQueue.push(event.audio);
		} else {
			session.pendingPartial = event.audio;
		}
	}
}

function ingestQueuedAudio(session: StreamingSession, endpointer: StreamEndpointer): void {
	for (const audio of session.audioQueue) ingestStreamEvents(session, endpointer.push(audio));
	session.audioQueue.length = 0;
}

function commitOnlineSegment(session: StreamingSession, transport: SttTransport, text: string): void {
	if (text.length > 0) {
		session.committed.push(text);
		transport.send({ type: "segment", id: session.id, index: session.segmentIndex++, text });
	}
	session.lastPartial = "";
}

function decodeOnlineStream(
	session: StreamingSession,
	transport: SttTransport,
	recognizer: SherpaOnlineRecognizer,
	stream: SherpaOnlineStream,
	final: boolean,
): void {
	while (recognizer.isReady(stream)) {
		recognizer.decode(stream);
		const text = recognizer.getResult(stream).text.trim();
		if (!final && text !== session.lastPartial) {
			session.lastPartial = text;
			transport.send({ type: "partial", id: session.id, text });
		}
		if (!final && recognizer.isEndpoint(stream)) {
			commitOnlineSegment(session, transport, text);
			recognizer.reset(stream);
		}
	}
}

async function pumpOnlineSession(
	session: StreamingSession,
	transport: SttTransport,
	recognizer: SherpaOnlineRecognizer,
): Promise<void> {
	await runOnModel(async () => {
		if (session.cancelled) return;
		const stream = (session.onlineStream ??= recognizer.createStream());
		for (const audio of session.audioQueue) {
			stream.acceptWaveform({ samples: audio, sampleRate: ASR_SAMPLE_RATE });
			decodeOnlineStream(session, transport, recognizer, stream, false);
		}
		session.audioQueue.length = 0;
		if (!session.ended) return;
		stream.acceptWaveform({ samples: ONLINE_TERMINAL_PADDING, sampleRate: ASR_SAMPLE_RATE });
		stream.inputFinished();
		decodeOnlineStream(session, transport, recognizer, stream, true);
		commitOnlineSegment(session, transport, recognizer.getResult(stream).text.trim());
		closeActivity(session, transport);
		transport.send({ type: "stream_done", id: session.id, text: session.committed.join(" ") });
		sessions.delete(session.id);
	});
}

/**
 * Drain a session's pending work: finalized segments first (committed in order),
 * then a single coalesced partial preview. Re-entrant-safe via `pumping`; new
 * audio that arrives mid-decode is picked up when the current decode resolves.
 */
async function pumpSession(session: StreamingSession, transport: SttTransport): Promise<void> {
	if (session.pumping) return;
	session.pumping = true;
	try {
		const [model, endpointer] = await Promise.all([session.model, session.endpointer]);
		if (model.engine === "sherpa" && model.mode === "online") {
			// Audio or Stop can arrive while awaiting the model lock; drain again
			// until neither queued audio nor an unfinished Stop remains.
			while (!session.cancelled && sessions.get(session.id) === session) {
				await pumpOnlineSession(session, transport, model.recognizer);
				if (session.audioQueue.length === 0 && !session.ended) break;
			}
			return;
		}
		if (!endpointer) throw new Error(`stt: ${session.spec.key} session started without an endpointer`);
		// Segmentation runs here rather than on message arrival: it needs the
		// loaded VAD, and audio that lands mid-decode is picked up on the next pass.
		while (!session.cancelled) {
			ingestQueuedAudio(session, endpointer);
			if (session.ended && !session.flushed) {
				session.flushed = true;
				session.pendingPartial = null;
				ingestStreamEvents(session, endpointer.flush());
				continue;
			}
			if (session.segmentQueue.length > 0) {
				const audio = session.segmentQueue.shift()!;
				const text = await runOnModel(() =>
					session.cancelled ? Promise.resolve("") : decodeSegment(model, session.spec, audio, session.language),
				);
				if (session.cancelled) return;
				if (text.length > 0) {
					session.committed.push(text);
					transport.send({ type: "segment", id: session.id, index: session.segmentIndex++, text });
				}
				continue;
			}
			if (session.pendingPartial) {
				const audio = session.pendingPartial;
				session.pendingPartial = null;
				const startedAt = performance.now();
				const text = await runOnModel(() =>
					session.cancelled ? Promise.resolve("") : decodeSegment(model, session.spec, audio, session.language),
				);
				if (session.cancelled) return;
				endpointer.notePartialDecode(performance.now() - startedAt);
				// Audio queued during the decode may already have closed this utterance.
				ingestQueuedAudio(session, endpointer);
				if (!session.ended && text.length > 0 && session.segmentQueue.length === 0) {
					transport.send({ type: "partial", id: session.id, text });
				}
				continue;
			}
			break;
		}
		if (session.flushed && !session.cancelled && session.segmentQueue.length === 0 && !session.pendingPartial) {
			closeActivity(session, transport);
			transport.send({ type: "stream_done", id: session.id, text: session.committed.join(" ") });
			sessions.delete(session.id);
		}
	} catch (error) {
		closeActivity(session, transport);
		if (!session.cancelled) transport.send({ type: "error", id: session.id, error: errorText(error) });
		sessions.delete(session.id);
	} finally {
		session.pumping = false;
	}
}

function handleStreamMessage(
	transport: SttTransport,
	message: Extract<
		SttWorkerInbound,
		{ type: "stream_start" | "stream_audio" | "stream_stop" | "stream_cancel" | "stream_detect" }
	>,
): void {
	if (message.type === "stream_start") {
		startStreamingSession(transport, message);
		return;
	}
	const session = sessions.get(message.id);
	if (!session || session.cancelled) return;
	switch (message.type) {
		case "stream_audio":
			if (session.ended) return;
			// Only gated audio reaches the online recognizer or its endpointer.
			session.audioQueue.push(message.audio);
			void pumpSession(session, transport);
			return;
		case "stream_detect":
			if (session.ended) return;
			feedActivity(session, transport, message.audio);
			return;
		case "stream_stop":
			if (session.ended) return;
			session.ended = true;
			session.pendingPartial = null;
			// Utterance models flush their trailing segment in the pump loop once the
			// endpointer has loaded; online models finalize on their own endpoint.
			void pumpSession(session, transport);
			return;
		case "stream_cancel":
			session.cancelled = true;
			session.audioQueue.length = 0;
			session.segmentQueue.length = 0;
			session.pendingPartial = null;
			closeActivity(session, transport);
			sessions.delete(message.id);
			return;
	}
}

export function startSttWorker(transport: SttTransport): void {
	transport.onMessage(message => {
		switch (message.type) {
			case "ping":
				transport.send({ type: "pong", id: message.id });
				return;
			case "transcribe":
			case "download":
			case "vad_prepare":
				void handleBatchRequest(transport, message);
				return;
			default:
				handleStreamMessage(transport, message);
				return;
		}
	});
}

/** Process entry of `__omp_worker_stt`: serve the daemon `speech` module over stdio frames. */
export function runSttWorker(): Promise<void> {
	return runFramedStdioWorker<SttWorkerInbound, SttWorkerOutbound>(startSttWorker);
}
