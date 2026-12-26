/**
 * `_session/steering` while an ACP prompt waits on background jobs. The client half is a real JSON-RPC
 * connection, so outcomes, prompt responses and updates are asserted as a client receives them.
 *
 * Contract: `injected` means the still-open prompt answers the message; `promptRequired` and `failed` mean the
 * message was never admitted, so a client may send it again.
 */
import { afterEach, describe, expect, it, vi } from "bun:test";
import type { MockHandler, MockResponse } from "@oh-my-pi/pi-ai/providers/mock";
import { AsyncJobManager } from "@oh-my-pi/pi-coding-agent/async";
import type { ExtensionAPI, ExtensionFactory } from "@oh-my-pi/pi-coding-agent/extensibility/extensions/types";
import type { AcpAgent } from "@oh-my-pi/pi-coding-agent/modes/acp/acp-agent";
import { createAcpConnection } from "@oh-my-pi/pi-coding-agent/modes/acp/acp-mode";
import type { AgentSession, AgentSessionEvent } from "@oh-my-pi/pi-coding-agent/session/agent-session";
import { convertToLlm, USER_INTERRUPT_LABEL } from "@oh-my-pi/pi-coding-agent/session/messages";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import * as imageLoading from "@oh-my-pi/pi-coding-agent/utils/image-loading";
import {
	type AnyMessage,
	type ContentBlock,
	type NewSessionResponse,
	ndJsonStream,
	type PromptResponse,
	RpcConnection,
	type SessionNotification,
	type SessionUpdate,
} from "@oh-my-pi/pi-utils/acp";
import {
	createExtensionSession,
	createTestSession,
	disposeTestSessions,
	harnessDir,
	onDispose,
	type TestSessionOptions,
} from "./helpers/t-agent-session-7";

type SteeringOutcome = { outcome: string; queue?: string; reason?: string };

const OWNER = "Lead";
const INJECTED = { outcome: "injected", queue: "steering" };
const PROMPT_REQUIRED = { outcome: "promptRequired", queue: "steering" };
// Normalization is always replaced by a spy, so the payload is never decoded.
const IMAGE: ContentBlock = { type: "image", mimeType: "image/png", data: "AAAA" };

afterEach(async () => {
	vi.restoreAllMocks();
	await disposeTestSessions();
	AsyncJobManager.resetForTests();
});

const text = (value: string): ContentBlock => ({ type: "text", text: value });

interface Gate {
	reached: Promise<void>;
	release(): void;
	wait(): Promise<void>;
}

/** `wait()` resolves `reached`, then blocks until `release()` or the test's cleanup. */
function hold(): Gate {
	const reached = Promise.withResolvers<void>();
	const gate = Promise.withResolvers<void>();
	onDispose(() => gate.resolve());
	return {
		reached: reached.promise,
		release: () => gate.resolve(),
		wait: () => {
			reached.resolve();
			return gate.promise;
		},
	};
}

/** Holds a reply until released. */
function heldReply(content: string) {
	const gate = hold();
	const respond = async (): Promise<MockResponse> => {
		await gate.wait();
		return { content: [content] };
	};
	return { ...gate, respond };
}

/** Holds image preparation, the last awaited step before a steer is admitted. */
function holdImagePreparation() {
	const gate = hold();
	vi.spyOn(imageLoading, "normalizeModelContextImages").mockImplementation(async images => {
		if (images?.length) await gate.wait();
		return images;
	});
	return gate;
}

/** Holds the next attempt to resume the run, before it takes anything from the queue. */
function holdResume(session: AgentSession): Gate {
	const gate = hold();
	const run = session.agent.continue.bind(session.agent);
	vi.spyOn(session.agent, "continue").mockImplementationOnce(async (...args) => {
		await gate.wait();
		await run(...args);
	});
	return gate;
}

/** Makes the first `times` preparations of a queued message that contains `needle` throw, after `gate`. */
function breakPreparation(session: AgentSession, needle: string, gate?: Gate, times = Number.POSITIVE_INFINITY): void {
	const runner = session.extensionRunner;
	if (!runner) throw new Error("Open the session with an extension");
	const emit = runner.emitBeforeAgentStart.bind(runner);
	vi.spyOn(runner, "emitBeforeAgentStart").mockImplementation(async (prompt, ...rest) => {
		if (!prompt.includes(needle) || times-- <= 0) return emit(prompt, ...rest);
		await gate?.wait();
		throw new Error("preparation exploded");
	});
}

/** Saves a session with one user message, and returns its file. */
async function savedSession(content: string): Promise<string> {
	const saved = SessionManager.create(harnessDir().path(), harnessDir().join("saved"));
	saved.appendMessage({ role: "user", content, timestamp: Date.now() });
	await saved.ensureOnDisk();
	const file = saved.getSessionFile()!;
	await saved.close();
	return file;
}

const noExtension: ExtensionFactory = () => {};

/** Lets every microtask and already-due macrotask run, without a wall-clock wait. */
async function flush(): Promise<void> {
	for (let i = 0; i < 5; i++) {
		const { promise, resolve } = Promise.withResolvers<void>();
		setImmediate(resolve);
		await promise;
	}
}

/** `/launch` sends a message of its own, so its prompt does not wait for the jobs that turn leaves running. */
const launchCommand: ExtensionFactory = pi => {
	pi.registerCommand("launch", {
		description: "Start background work",
		handler: async () => void pi.sendUserMessage("start the collector"),
	});
};

async function probeSkill(): Promise<TestSessionOptions["config"]> {
	const filePath = harnessDir().join("SKILL.md");
	await Bun.write(filePath, "---\nname: probe\ndescription: Probe\n---\nRun the probe.\n");
	const skill = { name: "probe", description: "Probe", filePath, baseDir: harnessDir().path(), source: "test" };
	return { skills: [skill], skillsSettings: { enableSkillCommands: true } };
}

/** Resolves once a finished job's result is queued for delivery. */
function jobQueued(session: AgentSession): Promise<void> {
	const queued = Promise.withResolvers<void>();
	const enqueue = session.yieldQueue.enqueueWithReceipt.bind(session.yieldQueue);
	vi.spyOn(session.yieldQueue, "enqueueWithReceipt").mockImplementation((kind, entry) => {
		const receipt = enqueue(kind, entry);
		if (kind === "async-result") queued.resolve();
		return receipt;
	});
	return queued.promise;
}

async function open(responses: MockHandler[], options: TestSessionOptions & { extension?: ExtensionFactory } = {}) {
	const { extension, config, settings, ...rest } = options;
	const manager = new AsyncJobManager({});
	AsyncJobManager.setInstance(manager);
	const sessionOptions: TestSessionOptions = {
		...rest,
		responses,
		settings: { "todo.enabled": false, ...(settings as Record<string, unknown> | undefined) },
		agent: { convertToLlm },
		config: { agentId: OWNER, asyncJobManager: manager, ...config },
	};
	const { session, mock, sessionManager } = extension
		? await createExtensionSession(extension, sessionOptions)
		: createTestSession(sessionOptions);

	const events: AgentSessionEvent[] = [];
	session.subscribe(event => void events.push(event));
	const updates: SessionUpdate[] = [];
	const clientToAgent = new TransformStream<Uint8Array>();
	const agentToClient = new TransformStream<Uint8Array>();
	let stall: { match: (message: AnyMessage) => boolean; gate: Gate } | undefined;
	const outbound = new TransformStream<AnyMessage, AnyMessage>({
		async transform(message, controller) {
			if (stall?.match(message)) await stall.gate.wait();
			controller.enqueue(message);
		},
	});
	const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable);
	void outbound.readable.pipeTo(agentStream.writable).catch(() => {});
	const client = new RpcConnection(ndJsonStream(clientToAgent.writable, agentToClient.readable), (method, params) => {
		if (method === "session/update") updates.push((params as SessionNotification).update);
		return undefined;
	});
	const created = Promise.withResolvers<AcpAgent>();
	createAcpConnection(
		{ readable: agentStream.readable, writable: outbound.writable },
		async () => session,
		undefined,
		created.resolve,
	);
	const acp = await created.promise;
	await client.request("initialize", { protocolVersion: 1, clientCapabilities: {} });
	const { sessionId } = await client.request<NewSessionResponse>("session/new", {
		cwd: harnessDir().path(),
		mcpServers: [],
	});

	return {
		acp,
		client,
		/** Holds the first outbound message `match` accepts, and everything behind it. */
		stallWire(match: (message: AnyMessage) => boolean) {
			const gate = hold();
			stall = { match, gate };
			return gate;
		},
		session,
		sessionManager,
		manager,
		mock,
		events,
		sessionId,
		/** Sends a prompt; `settled` tells whether the client has its response yet. */
		prompt(value: string) {
			const state = { settled: false };
			const response = client.request<PromptResponse>("session/prompt", {
				sessionId,
				prompt: [text(value)],
			});
			response.then(
				() => (state.settled = true),
				() => (state.settled = true),
			);
			return { response: response, state };
		},
		steer(prompt: ContentBlock[] | string, queue?: "followUp") {
			return client.request<SteeringOutcome>("_session/steering", {
				sessionId,
				prompt: typeof prompt === "string" ? [text(prompt)] : prompt,
				...(queue ? { _meta: { steering: { queue } } } : {}),
			});
		},
		/** A background job of this agent that finishes when released. */
		job(id: string, result: string) {
			const gate = hold();
			manager.register(
				"bash",
				id,
				async ({ signal }) => {
					signal.addEventListener("abort", gate.release, { once: true });
					await gate.wait();
					return result;
				},
				{ id, ownerId: OWNER },
			);
			return gate;
		},
		/** Resolves at the run's next pause for outside work. */
		paused() {
			const { promise, resolve } = Promise.withResolvers<void>();
			const unsubscribe = session.subscribe(event => {
				if (event.type !== "agent_pause" || !event.awaiting) return;
				unsubscribe();
				resolve();
			});
			return promise;
		},
		/** Resolves once the model's turn with this answer is over. */
		async replied(answer: string) {
			while (!session.agent.state.messages.some(message => JSON.stringify(message).includes(answer))) await flush();
			await session.agent.waitForIdle();
			await flush();
		},
		/** Agent text the client received. */
		streamed: () =>
			updates
				.flatMap(update =>
					update.sessionUpdate === "agent_message_chunk" && update.content.type === "text"
						? [update.content.text]
						: [],
				)
				.join("\n"),
		/** How many messages of the transcript carry `needle`. */
		delivered: (needle: string) =>
			session.agent.state.messages.filter(message => JSON.stringify(message).includes(needle)).length,
		/** Whether any model request carried `needle`. */
		modelSaw: (needle: string, call?: number) =>
			(call === undefined ? mock.calls : mock.calls.slice(call, call + 1)).some(({ context }) =>
				context.messages.some(message => JSON.stringify(message).includes(needle)),
			),
		runEnds: () => events.filter(event => event.type === "agent_end").length,
	};
}

describe("ACP steering while a prompt waits on background jobs", () => {
	it("resumes the paused run in the same prompt and still delivers the job", async () => {
		const usage = { input: 10, output: 5, totalTokens: 15 };
		const rig = await open([
			{ content: ["initial answer"], usage },
			{ content: ["steered answer"], usage },
			{ content: ["job answer"], usage },
		]);
		await rig.session.goalRuntime.createGoal({ objective: "finish the migration" });
		const job = rig.job("collector", "JOB-RESULT");
		const firstPause = rig.paused();
		const { response, state } = rig.prompt("start the collector");
		await firstPause;

		const secondPause = rig.paused();
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await secondPause;
		expect(rig.modelSaw("CHANGE-DIRECTION", 1)).toBe(true);
		expect(rig.streamed()).toContain("steered answer");
		// The job still runs, and the prompt and its run are still open.
		expect(rig.manager.getJob("collector")?.status).toBe("running");
		expect({ settled: state.settled, runEnds: rig.runEnds() }).toEqual({ settled: false, runEnds: 0 });

		job.release();
		const { stopReason, usage: reported } = await response;
		expect(stopReason).toBe("end_turn");
		// All three model calls count against the one prompt.
		expect(reported).toMatchObject({ inputTokens: 30, outputTokens: 15 });
		expect(rig.streamed()).toContain("job answer");
		expect(rig.runEnds()).toBe(1);
		expect([rig.delivered("CHANGE-DIRECTION"), rig.delivered("JOB-RESULT")]).toEqual([1, 1]);
		expect(rig.session.getGoalModeState()).toMatchObject({ enabled: true, goal: { status: "active" } });
		expect(
			rig.sessionManager.getEntries().some(entry => entry.type === "mode_change" && entry.mode === "goal_paused"),
		).toBe(false);
	});

	it("keeps waiting for the job through many steers", async () => {
		const count = 5;
		const rig = await open(Array.from({ length: count + 2 }, (_, i) => ({ content: [`answer ${i}`] })));
		const job = rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response, state } = rig.prompt("start");
		await paused;
		for (let i = 1; i <= count; i++) {
			paused = rig.paused();
			expect(await rig.steer(`STEER-${i}`)).toEqual(INJECTED);
			await paused;
			expect(rig.streamed()).toContain(`answer ${i}`);
		}
		await flush();
		expect(state.settled).toBe(false);
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain(`answer ${count + 1}`);
		expect([rig.delivered("JOB-RESULT"), rig.runEnds()]).toEqual([1, 1]);
	});

	it("tells steers with the same text apart", async () => {
		const rig = await open(Array.from({ length: 4 }, () => ({ content: ["answer"] })));
		rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const preparation = holdImagePreparation();
		// Three messages read the same; the last is still being prepared when the prompt ends.
		const late = rig.steer([text("SAME-TEXT"), IMAGE]);
		await preparation.reached;
		paused = rig.paused();
		expect(await Promise.all([rig.steer("SAME-TEXT"), rig.steer("SAME-TEXT")])).toEqual([INJECTED, INJECTED]);
		await paused;
		expect(rig.delivered("SAME-TEXT")).toBe(2);
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await response).stopReason).toBe("end_turn");
		preparation.release();
		expect(await late).toEqual(PROMPT_REQUIRED);
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.delivered("SAME-TEXT")).toBe(2);
	});

	it("delivers a follow-up into the paused run", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["followed up"] }, { content: ["job answer"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const pausedAgain = rig.paused();
		expect(await rig.steer("THEN-TEST", "followUp")).toEqual({ outcome: "injected", queue: "followUp" });
		await pausedAgain;
		expect(rig.modelSaw("THEN-TEST", 1)).toBe(true);
		job.release();
		expect((await response).stopReason).toBe("end_turn");
	});

	it("steers a paused prompt that ran a skill", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["steered answer"] }, { content: ["job answer"] }], {
			config: await probeSkill(),
		});
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("/skill:probe");
		await paused;
		expect(rig.modelSaw("Run the probe.", 0)).toBe(true);
		const pausedAgain = rig.paused();
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await pausedAgain;
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.delivered("CHANGE-DIRECTION"), rig.runEnds()]).toEqual([1, 1]);
	});

	it.each([
		["job first", ["job", "steer"]],
		["steer first", ["steer", "job"]],
	] as const)("delivers a job and a steer that land together once each, %s", async (_name, order) => {
		// One turn takes both, or a wake turn follows: the spare reply covers the second case.
		const rig = await open([{ content: ["initial"] }, { content: ["next"] }, { content: ["next"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;

		let steer: Promise<SteeringOutcome> | undefined;
		for (const step of order) {
			if (step === "job") job.release();
			else steer = rig.steer("CHANGE-DIRECTION");
		}
		expect(await steer!).toEqual(INJECTED);
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.delivered("CHANGE-DIRECTION"), rig.delivered("JOB-RESULT"), rig.runEnds()]).toEqual([1, 1, 1]);
		// Neither was folded silently: the last request had both.
		const last = rig.mock.calls.length - 1;
		expect([rig.modelSaw("CHANGE-DIRECTION", last), rig.modelSaw("JOB-RESULT", last)]).toEqual([true, true]);
	});

	it("delivers a steer admitted while a finished job's result waits for its wake turn", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["next"] }, { content: ["next"] }]);
		const queued = jobQueued(rig.session);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		job.release();
		await queued;
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.delivered("CHANGE-DIRECTION"), rig.delivered("JOB-RESULT"), rig.runEnds()]).toEqual([1, 1, 1]);
	});

	it("injects into the turn a finished job started in the same prompt", async () => {
		const wake = heldReply("job answer");
		const rig = await open([{ content: ["initial"] }, wake.respond, { content: ["steered answer"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		job.release();
		await wake.reached;
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		wake.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("steered answer");
		expect([rig.delivered("CHANGE-DIRECTION"), rig.runEnds()]).toEqual([1, 1]);
	});

	it("keeps the prompt open for an admitted steer when the last job goes away before the run resumes", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["steered answer"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response, state } = rig.prompt("start");
		await paused;
		const resume = holdResume(rig.session);
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await resume.reached;
		// Nothing but the admitted steer holds the run now.
		rig.manager.cancel("collector", { ownerId: OWNER });
		await flush();
		expect({ settled: state.settled, runEnds: rig.runEnds() }).toEqual({ settled: false, runEnds: 0 });
		resume.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("steered answer");
		expect(rig.runEnds()).toBe(1);
	});

	it("answers a steer admitted under a command's prompt before that prompt ends", async () => {
		const steered = heldReply("steered answer");
		const rig = await open([{ content: ["command answer"] }, steered.respond, { content: ["job answer"] }], {
			extension: launchCommand,
		});
		const job = rig.job("collector", "JOB-RESULT");
		// The command's prompt ends once the message it sent is done: keep that open past the pause.
		const sent = hold();
		const send = rig.session.sendUserMessage.bind(rig.session);
		vi.spyOn(rig.session, "sendUserMessage").mockImplementation(async (...args) => {
			await send(...args);
			await sent.wait();
		});
		let paused = rig.paused();
		const { response, state } = rig.prompt("/launch");
		await paused;
		// Something else in the session holds the queue, so the steer waits there first.
		const drain = hold();
		const drained = rig.session.withQueueDrainPaused(() => drain.wait());
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		sent.release();
		await flush();
		expect(state.settled).toBe(false);
		drain.release();
		await drained;
		await steered.reached;
		expect(state.settled).toBe(false);
		paused = rig.paused();
		steered.release();
		await paused;
		// The steer joined the wait for the job: the prompt reports that too.
		await flush();
		expect(state.settled).toBe(false);
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("steered answer");
		expect(rig.streamed()).toContain("job answer");
	});

	it("takes a steer in the turn a command starts after it moved to a new branch", async () => {
		const second = heldReply("second turn");
		const rig = await open([{ content: ["first turn"] }, second.respond, { content: ["steered answer"] }], {
			extension: pi => {
				pi.registerCommand("branch-and-go-on", {
					description: "Draft, start over from before the draft, then go on",
					handler: async (_args, ctx) => {
						await pi.sendUserMessage("first task");
						await ctx.waitForIdle();
						const draft = ctx.sessionManager
							.getBranch()
							.find(entry => entry.type === "message" && entry.message.role === "user");
						await ctx.branch(draft!.id);
						pi.sendMessage({ customType: "task", content: "second task", display: true }, { triggerTurn: true });
						await second.reached;
						await ctx.waitForIdle();
					},
				});
			},
		});
		const { response } = rig.prompt("/branch-and-go-on");
		await second.reached;
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		second.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("steered answer");
		expect(rig.mock.calls).toHaveLength(3);
	});

	it("answers a steer before a built-in command's prompt ends", async () => {
		const steered = heldReply("steered answer");
		let notify = (): void => {};
		const rig = await open([{ content: ["build answer"] }, steered.respond], {
			extension: pi => {
				// As a build watcher does, whenever its build ends.
				notify = () => pi.sendUserMessage("the build is done");
			},
		});
		const usage = hold();
		vi.spyOn(rig.session, "fetchUsageReports").mockImplementation(async () => {
			await usage.wait();
			return null;
		});
		const { response, state } = rig.prompt("/usage");
		await usage.reached;
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		notify();
		await paused;
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await steered.reached;
		usage.release();
		await flush();
		expect(state.settled).toBe(false);
		steered.release();
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("steered answer");
	});

	it("takes more steers while a steered command's prompt waits for its job", async () => {
		const first = heldReply("command answer");
		const rig = await open(
			[first.respond, { content: ["first steer"] }, { content: ["second steer"] }, { content: ["job answer"] }],
			{ extension: launchCommand },
		);
		const job = rig.job("collector", "JOB-RESULT");
		const { response, state } = rig.prompt("/launch");
		await first.reached;
		expect(await rig.steer("ONE")).toEqual(INJECTED);
		let paused = rig.paused();
		first.release();
		await paused;
		await flush();
		expect(state.settled).toBe(false);
		paused = rig.paused();
		expect(await rig.steer("TWO")).toEqual(INJECTED);
		await paused;
		expect(rig.streamed()).toContain("second steer");
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.delivered("ONE"), rig.delivered("TWO"), rig.runEnds()]).toEqual([1, 1, 1]);
	});

	it.each([
		["steer", undefined, "followUp"],
		["follow-up", "followUp", undefined],
	] as const)("still delivers other input when a %s cannot be prepared", async (_name, broken, good) => {
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }, { content: ["job answer"] }], {
			extension: noExtension,
		});
		const job = rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const preparation = hold();
		breakPreparation(rig.session, "BROKEN", preparation);
		expect((await rig.steer("BROKEN", broken)).outcome).toBe("injected");
		await preparation.reached;
		expect((await rig.steer("GOOD", good)).outcome).toBe("injected");
		paused = rig.paused();
		preparation.release();
		await paused;
		expect([rig.modelSaw("GOOD"), rig.modelSaw("BROKEN")]).toEqual([true, false]);
		job.release();
		await expect(response).rejects.toMatchObject({ data: { details: "preparation exploded" } });
		expect(rig.streamed().split("preparation exploded")).toHaveLength(2);
		expect(rig.streamed()).toContain("job answer");
	});

	it("admits into the pause a streaming turn reached while the steer was prepared", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond, { content: ["steered answer"] }, { content: ["job answer"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const { response } = rig.prompt("start");
		await first.reached;
		const preparation = holdImagePreparation();
		const steer = rig.steer([text("CHANGE-DIRECTION"), IMAGE]);
		await preparation.reached;
		const paused = rig.paused();
		first.release();
		await paused;
		const pausedAgain = rig.paused();
		preparation.release();
		expect(await steer).toEqual(INJECTED);
		await pausedAgain;
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.runEnds()).toBe(1);
	});
});

describe("ACP steering that is not admitted", () => {
	it("hands an idle session's message back, before and after a prompt", async () => {
		const rig = await open([{ content: ["one"] }]);
		expect(await rig.steer("IDLE-STEER")).toEqual(PROMPT_REQUIRED);
		await rig.prompt("start").response;
		expect(await rig.steer("IDLE-STEER")).toEqual(PROMPT_REQUIRED);
		await rig.session.waitForIdle();
		expect({ calls: rig.mock.calls.length, queued: rig.session.agent.hasQueuedMessages() }).toEqual({
			calls: 1,
			queued: false,
		});
	});

	// Each case ends the prompt the steer targeted while the steer is still being prepared.
	it.each(["cancelled", "settled"] as const)(
		"hands a steer back when its paused prompt is %s first, without leaking it to the next prompt",
		async ending => {
			const next = heldReply("next answer");
			const rig = await open([{ content: ["initial"] }, next.respond]);
			rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response } = rig.prompt("start");
			await paused;
			const preparation = holdImagePreparation();
			const steer = rig.steer([text("LATE-STEER"), IMAGE]);
			await preparation.reached;
			if (ending === "cancelled") await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
			else rig.manager.cancel("collector", { ownerId: OWNER });
			expect((await response).stopReason).toBe(ending === "cancelled" ? "cancelled" : "end_turn");
			// Nothing for the successor to wait for.
			rig.manager.cancel("collector", { ownerId: OWNER });

			// The successor streams, client-owned, when the steer reaches its admission check.
			const successor = rig.prompt("next");
			await next.reached;
			preparation.release();
			expect(await steer).toEqual(PROMPT_REQUIRED);
			next.release();
			expect((await successor.response).stopReason).toBe("end_turn");
			expect([rig.modelSaw("LATE-STEER"), rig.session.agent.hasQueuedMessages()]).toEqual([false, false]);
		},
	);

	it("hands a steer back when its streaming prompt was replaced while it was prepared", async () => {
		const [first, next] = [heldReply("first answer"), heldReply("next answer")];
		const rig = await open([first.respond, next.respond]);
		const { response } = rig.prompt("start");
		await first.reached;
		const preparation = holdImagePreparation();
		const steer = rig.steer([text("LATE-STEER"), IMAGE]);
		await preparation.reached;
		first.release();
		await response;
		const successor = rig.prompt("next");
		await next.reached;
		preparation.release();
		expect(await steer).toEqual(PROMPT_REQUIRED);
		next.release();
		await successor.response;
		expect([rig.modelSaw("LATE-STEER"), rig.session.agent.hasQueuedMessages()]).toEqual([false, false]);
	});

	it("hands a steer back once the prompt is settling", async () => {
		const rig = await open([{ content: ["initial"] }]);
		const settling = hold();
		const waitForIdle = rig.session.waitForIdle.bind(rig.session);
		vi.spyOn(rig.session, "waitForIdle").mockImplementation(async () => {
			await settling.wait();
			await waitForIdle();
		});
		const { response, state } = rig.prompt("start");
		await settling.reached;
		expect(state.settled).toBe(false);
		expect(await rig.steer("LATE-STEER")).toEqual(PROMPT_REQUIRED);
		settling.release();
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.mock.calls.length, rig.session.agent.hasQueuedMessages()]).toEqual([1, false]);
	});

	it("hands a steer back when the session was reset while it was prepared", async () => {
		const rig = await open([{ content: ["initial"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const preparation = holdImagePreparation();
		const steer = rig.steer([text("LATE-STEER"), IMAGE]);
		await preparation.reached;
		await rig.session.newSession();
		preparation.release();
		expect(await steer).toEqual(PROMPT_REQUIRED);
		expect([rig.mock.calls.length, rig.session.agent.hasQueuedMessages()]).toEqual([1, false]);
		await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
		await response;
	});

	it("hands a steer back in a turn that a replacement session started for no prompt", async () => {
		const background = heldReply("synced");
		const rig = await open([{ content: ["initial"] }, background.respond], {
			extension: pi =>
				pi.on("session_switch", async () =>
					pi.sendMessage({ customType: "sync", content: "SYNC", display: true }, { triggerTurn: true }),
				),
		});
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		await rig.session.newSession();
		await background.reached;
		expect(await rig.steer("FOR-OLD-SESSION")).toEqual(PROMPT_REQUIRED);
		background.release();
		await rig.session.waitForIdle();
		expect(rig.modelSaw("FOR-OLD-SESSION")).toBe(false);
		await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
		await response;
	});

	it("hands a steer back while the prompt it targets is set up over a run an earlier prompt left paused", async () => {
		const rig = await open([{ content: ["command answer"] }, { content: ["skill answer"] }], {
			extension: launchCommand,
			config: await probeSkill(),
		});
		rig.job("collector", "JOB-RESULT");
		await rig.prompt("/launch").response;
		expect(rig.session.isRunActive).toBe(true);
		const setup = hold();
		const build = rig.session.buildUserSkillPrompt.bind(rig.session);
		vi.spyOn(rig.session, "buildUserSkillPrompt").mockImplementation(async (...args) => {
			await setup.wait();
			return build(...args);
		});
		const { response } = rig.prompt("/skill:probe");
		await setup.reached;
		expect(await rig.steer("WRONG-RUN")).toEqual(PROMPT_REQUIRED);
		await flush();
		expect(rig.mock.calls.length).toBe(1);
		setup.release();
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("WRONG-RUN")).toBe(false);
	});

	it("takes a steer in the pause while the command that started the run is still working", async () => {
		const first = heldReply("command answer");
		const command = hold();
		const rig = await open([first.respond, { content: ["steered answer"] }, { content: ["job answer"] }], {
			extension: pi => {
				pi.registerCommand("launch-and-wait", {
					description: "Start background work and keep going",
					handler: async () => {
						pi.sendUserMessage("start the collector");
						await command.wait();
					},
				});
			},
		});
		const job = rig.job("collector", "JOB-RESULT");
		const { response } = rig.prompt("/launch-and-wait");
		await first.reached;
		first.release();
		// The run announces no pause while a command's handler is still at work.
		await rig.replied("command answer");
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await rig.replied("steered answer");
		command.release();
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("job answer");
	});

	it("hands a steer back while a cancelled command's late message streams with no prompt open", async () => {
		const late = heldReply("late answer");
		const command = hold();
		const rig = await open([late.respond, { content: ["orphan answer"] }], {
			extension: pi => {
				pi.registerCommand("late-message", {
					description: "Send a message late",
					handler: async () => {
						await command.wait();
						pi.sendUserMessage("LATE-COMMAND");
					},
				});
			},
		});
		const { response } = rig.prompt("/late-message");
		await command.reached;
		await rig.acp.cancel({ sessionId: rig.sessionId });
		await response;
		command.release();
		await late.reached;
		expect(await rig.steer("ORPHAN")).toEqual(PROMPT_REQUIRED);
		late.release();
		await rig.session.waitForIdle();
		expect(rig.modelSaw("ORPHAN")).toBe(false);
	});

	it("does not queue into a run that no prompt waits for", async () => {
		const rig = await open([{ content: ["command answer"] }], { extension: launchCommand });
		rig.job("collector", "JOB-RESULT");
		await rig.prompt("/launch").response;
		expect(rig.session.isRunActive).toBe(true);
		// A host that names no prompt can only join a turn that streams.
		expect(await rig.session.joinActiveTurn("ORPHAN")).toBe(false);
		expect(rig.session.agent.hasQueuedMessages()).toBe(false);
	});

	it("hands a steer back while a session switch is under way over a paused prompt", async () => {
		const switching = hold();
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }], {
			extension: pi => pi.on("session_before_switch", async () => void (await switching.wait())),
		});
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const preparation = holdImagePreparation();
		const steer = rig.steer([text("LATE-STEER"), IMAGE]);
		await preparation.reached;
		const reset = rig.session.newSession();
		await switching.reached;
		preparation.release();
		expect(await steer).toEqual(PROMPT_REQUIRED);
		switching.release();
		await reset;
		await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
		await response;
	});

	it("steers the reply an extension's session hook is waiting for", async () => {
		const intro = heldReply("intro");
		const rig = await open([intro.respond, { content: ["steered answer"] }], {
			extension: pi => {
				pi.on("session_switch", async () => pi.sendUserMessage("introduce the new session"));
				pi.registerCommand("start-over", {
					description: "Start a new session",
					handler: async (_args, ctx) => void (await ctx.newSession()),
				});
			},
		});
		const { response } = rig.prompt("/start-over");
		await intro.reached;
		expect(rig.session.isSessionTransitioning).toBe(true);
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		intro.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("intro");
		expect(rig.streamed()).toContain("steered answer");
		expect(rig.delivered("CHANGE-DIRECTION")).toBe(1);
	});

	describe("when a reply began before a resumed session was connected again", () => {
		/** Resumes a saved session. Its hook starts `intro`, and `hookWork` keeps it from being connected again. */
		async function restore(
			intro: ReturnType<typeof heldReply>,
			answer: MockHandler = { content: ["steered answer"] },
			hookWork: () => Promise<void> = () => intro.reached,
		) {
			const resumed = Promise.withResolvers<void>();
			let file = "";
			const rig = await open([intro.respond, answer], {
				sessionManager: "persisted",
				extension: pi => {
					pi.on("session_switch", async event => {
						if (event.reason !== "resume") return;
						void pi.sendUserMessage("introduce the restored project");
						await hookWork();
					});
					pi.registerCommand("restore-project", {
						description: "Resume a saved session",
						handler: async (_args, ctx) => {
							await ctx.switchSession(file);
							resumed.resolve();
						},
					});
				},
			});
			file = await savedSession("previous task");
			const prompt = rig.prompt("/restore-project");
			await intro.reached;
			return { rig, prompt, resumed: resumed.promise };
		}

		it("steers it at once", async () => {
			const intro = heldReply("intro");
			const { rig, prompt, resumed } = await restore(intro);
			await resumed;
			// The reply still waits for its release, so the steer is not held until the reply ends.
			expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
			intro.release();
			expect((await prompt.response).stopReason).toBe("end_turn");
			expect(rig.streamed()).toContain("steered answer");
			expect(rig.delivered("CHANGE-DIRECTION")).toBe(1);
		});

		it("does not report a steer as dropped that the model took meanwhile", async () => {
			const intro = heldReply("intro");
			const answer = heldReply("steered answer");
			const connect = hold();
			const { rig, prompt, resumed } = await restore(intro, answer.respond, connect.wait);
			expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
			intro.release();
			await answer.reached;
			connect.release();
			await resumed;
			answer.release();
			expect((await prompt.response).stopReason).toBe("end_turn");
			expect(rig.streamed()).toBe("steered answer");
		});

		it("shows why a steer into it could not be delivered", async () => {
			const intro = heldReply("intro");
			const { rig, prompt, resumed } = await restore(intro);
			await resumed;
			breakPreparation(rig.session, "BROKEN");
			expect(await rig.steer("BROKEN")).toEqual(INJECTED);
			await flush();
			expect(prompt.state.settled).toBe(false);
			intro.release();
			await expect(prompt.response).rejects.toMatchObject({ code: -32603 });
			expect(rig.streamed()).toContain("intro");
			expect(rig.streamed()).toContain("preparation exploded");
			expect(rig.session.isRunActive).toBe(false);
		});
	});

	it("refuses a steer the cost cap would keep from the model", async () => {
		const rig = await open([{ content: ["initial"] }], { settings: { "session.maxCost": 1 } });
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		rig.session.costGate.record(1.2);
		const { outcome, reason } = await rig.steer("NO-BUDGET");
		expect(outcome).toBe("failed");
		expect(reason).toContain("Cost cap reached");
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.delivered("NO-BUDGET"), rig.session.agent.hasQueuedMessages()]).toEqual([0, false]);
	});

	it("hands a steer back while a command's prompt is ending over a paused run", async () => {
		const rig = await open([{ content: ["command answer"] }], { extension: launchCommand });
		rig.job("collector", "JOB-RESULT");
		// The command's prompt does not wait for the job: it ends once its updates reached the client.
		const wire = rig.stallWire(message => JSON.stringify(message).includes("command answer"));
		const paused = rig.paused();
		const { response } = rig.prompt("/launch");
		await wire.reached;
		await paused;
		await flush();
		// The reply would wait behind the stalled update, so ask the agent directly.
		const steer = await rig.acp.extMethod("_session/steering", {
			sessionId: rig.sessionId,
			prompt: [text("LATE-STEER")],
		});
		expect(steer).toEqual(PROMPT_REQUIRED);
		wire.release();
		expect((await response).stopReason).toBe("end_turn");
		expect([rig.modelSaw("LATE-STEER"), rig.session.agent.hasQueuedMessages()]).toEqual([false, false]);
	});
});

describe("ACP steering failures", () => {
	it("reports a failure before admission as failed and leaves the prompt waiting", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["job answer"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response, state } = rig.prompt("start");
		await paused;
		vi.spyOn(imageLoading, "normalizeModelContextImages").mockRejectedValue(new Error("image decode failed"));
		expect(await rig.steer([text("BROKEN-STEER"), IMAGE])).toEqual({
			outcome: "failed",
			reason: "image decode failed",
		});
		await flush();
		expect({ settled: state.settled, calls: rig.mock.calls.length }).toEqual({ settled: false, calls: 1 });
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("BROKEN-STEER")).toBe(false);
	});

	it("keeps injected when steered requests fail, shows each error once and still delivers the job", async () => {
		const rig = await open([
			{ content: ["initial"] },
			{ throw: "first request exploded" },
			{ throw: "second request exploded" },
			{ content: ["job answer"] },
		]);
		const job = rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		for (const message of ["FIRST-STEER", "SECOND-STEER"]) {
			paused = rig.paused();
			expect(await rig.steer(message)).toEqual(INJECTED);
			await paused;
		}
		job.release();
		expect((await response).stopReason).toBe("end_turn");
		for (const error of ["first request exploded", "second request exploded"]) {
			expect(rig.streamed().split(error)).toHaveLength(2);
		}
		expect(rig.streamed()).toContain("job answer");
		expect([rig.delivered("FIRST-STEER"), rig.delivered("SECOND-STEER"), rig.runEnds()]).toEqual([1, 1, 1]);
	});

	it("reports a failed steered request once when its job goes away without a turn", async () => {
		const rig = await open([{ content: ["initial"] }, { throw: "steered request exploded" }]);
		rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		paused = rig.paused();
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await paused;
		rig.manager.cancel("collector", { ownerId: OWNER });
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect(rig.streamed().split("steered request exploded")).toHaveLength(2);
	});

	// The message never reaches the model, so the prompt that owns it must fail. It still waits for its job
	// first: rejecting at once would leave the job's result with no prompt to arrive in.
	it.each(["paused", "streaming"] as const)(
		"fails the prompt, once its job is done, when a steer admitted while %s cannot be delivered",
		async phase => {
			const first = heldReply("initial");
			const rig = await open([first.respond, { content: ["job answer"] }, { content: ["next answer"] }], {
				extension: noExtension,
			});
			const job = rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response, state } = rig.prompt("start");
			await first.reached;
			if (phase === "paused") {
				first.release();
				await paused;
			}
			breakPreparation(rig.session, "CHANGE-DIRECTION");
			expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
			first.release();
			await paused;
			await flush();
			// The client sees the failure at once, while the prompt keeps waiting for the job.
			expect(rig.streamed().split("preparation exploded")).toHaveLength(2);
			expect({ settled: state.settled, queued: rig.session.agent.hasQueuedMessages() }).toEqual({
				settled: false,
				queued: false,
			});

			job.release();
			await expect(response).rejects.toMatchObject({ code: -32603, data: { details: "preparation exploded" } });
			expect(rig.streamed()).toContain("job answer");
			expect(rig.streamed().split("preparation exploded")).toHaveLength(2);
			expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
			expect(rig.modelSaw("CHANGE-DIRECTION")).toBe(false);
		},
	);

	it("does not run a steer again that could not be prepared while the prompt streams", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond, { content: ["job answer"] }, { content: ["spare"] }], {
			extension: noExtension,
		});
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await first.reached;
		breakPreparation(rig.session, "BAD", undefined, 1);
		expect(await rig.steer("BAD")).toEqual(INJECTED);
		first.release();
		await paused;
		await flush();
		expect(rig.streamed().split("preparation exploded")).toHaveLength(2);
		job.release();
		await expect(response).rejects.toMatchObject({ data: { details: "preparation exploded" } });
		expect([rig.modelSaw("BAD"), rig.modelSaw("JOB-RESULT")]).toEqual([false, true]);
	});

	it("wakes for a job that finishes while a steer that cannot be delivered is prepared", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["job answer"] }], { extension: noExtension });
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const preparation = hold();
		breakPreparation(rig.session, "CHANGE-DIRECTION", preparation);
		const queued = jobQueued(rig.session);
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await preparation.reached;
		job.release();
		await queued;
		preparation.release();
		await expect(response).rejects.toMatchObject({ data: { details: "preparation exploded" } });
		expect(rig.streamed()).toContain("job answer");
		expect(rig.streamed().split("preparation exploded")).toHaveLength(2);
		expect([rig.modelSaw("JOB-RESULT"), rig.modelSaw("CHANGE-DIRECTION")]).toEqual([true, false]);
	});

	it.each(["job", "steer"] as const)(
		"shows the error of a steered turn that failed before its request when a %s resumes the run at once",
		async next => {
			const rig = await open([{ content: ["initial"] }, { content: ["later"] }, { content: ["job answer"] }]);
			const job = rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response } = rig.prompt("start");
			await paused;
			const call = hold();
			const remove = rig.session.agent.addBeforeModelCallHook(async () => {
				remove();
				await call.wait();
				throw new Error("request setup exploded");
			});
			expect(await rig.steer("FIRST-STEER")).toEqual(INJECTED);
			await call.reached;
			if (next === "job") job.release();
			else expect(await rig.steer("SECOND-STEER")).toEqual(INJECTED);
			await flush();
			call.release();
			job.release();
			expect((await response).stopReason).toBe("end_turn");
			expect(rig.streamed().split("request setup exploded")).toHaveLength(2);
			expect(rig.streamed()).toContain("later");
		},
	);

	it("fails the prompt when the cost cap stops the run before an admitted steer's request", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond], { settings: { "session.maxCost": 1 } });
		rig.job("collector", "JOB-RESULT");
		const { response, state } = rig.prompt("start");
		await first.reached;
		const paused = rig.paused();
		expect(await rig.steer("NO-BUDGET")).toEqual(INJECTED);
		rig.session.costGate.record(1.2);
		first.release();
		await paused;
		await flush();
		expect(rig.streamed().split("Cost cap reached")).toHaveLength(2);
		expect([state.settled, rig.modelSaw("NO-BUDGET")]).toEqual([false, false]);
		rig.manager.cancel("collector", { ownerId: OWNER });
		await expect(response).rejects.toMatchObject({ code: -32603 });
	});

	it("fails the prompt when the session is replaced before an admitted steer reached the model", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const resume = holdResume(rig.session);
		expect(await rig.steer("ABANDONED")).toEqual(INJECTED);
		await resume.reached;
		const reset = rig.session.newSession();
		resume.release();
		await reset;
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("ABANDONED")).toBe(false);
	});

	it("fails the prompt when a steer was taken while its streaming reply is about to be replaced", async () => {
		const first = heldReply("initial");
		const switching = hold();
		const rig = await open([first.respond, { content: ["next answer"] }], {
			extension: pi => pi.on("session_before_switch", async () => void (await switching.wait())),
		});
		const { response } = rig.prompt("start");
		const outcome = response.then(
			() => "resolved",
			() => "rejected",
		);
		await first.reached;
		const reset = rig.session.newSession();
		await switching.reached;
		expect(await rig.steer("DROPPED")).toEqual(INJECTED);
		switching.release();
		first.release();
		await reset;
		expect(await outcome).toBe("rejected");
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("DROPPED")).toBe(false);
	});

	it("rejects for a dropped steer only once the session switch is over", async () => {
		const first = heldReply("draft");
		const switching = hold();
		const inHook = hold();
		let file = "";
		const rig = await open([first.respond, { content: ["next answer"] }], {
			sessionManager: "persisted",
			extension: pi => {
				pi.on("session_switch", async () => void (await inHook.wait()));
				pi.registerCommand("restart", {
					description: "Draft, then go to a saved session",
					handler: async (_args, ctx) => {
						void pi.sendUserMessage("OLD-SESSION");
						await switching.wait();
						await ctx.switchSession(file);
					},
				});
			},
		});
		file = await savedSession("SAVED-SESSION");
		const { response, state } = rig.prompt("/restart");
		await first.reached;
		expect(await rig.steer("DROPPED")).toEqual(INJECTED);
		switching.release();
		first.release();
		await inHook.reached;
		await flush();
		// The client may send its next prompt as soon as this one is over.
		expect(state.settled).toBe(false);
		inHook.release();
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(["OLD-SESSION", "SAVED-SESSION"].map(text => rig.modelSaw(text, 1))).toEqual([false, true]);
		expect(rig.streamed()).toContain("next answer");
	});

	it.each(["answered", "dropped"])(
		"ends a command whose steer was %s only once a later session switch is over",
		async fate => {
			const first = heldReply("initial");
			const last = heldReply("last answer");
			const trigger = hold();
			const inHook = hold();
			let switched: Promise<unknown> = Promise.resolve();
			let file = "";
			const rig = await open([first.respond, { content: ["steered answer"] }, last.respond], {
				sessionManager: "persisted",
				extension: pi => {
					pi.on("session_switch", async () => void (await inHook.wait()));
					pi.registerCommand("watch", {
						description: "Work, and go to a saved session when told to",
						handler: async (_args, ctx) => {
							switched = trigger.wait().then(() => ctx.switchSession(file));
							await pi.sendUserMessage("OLD-SESSION");
						},
					});
				},
			});
			file = await savedSession("SAVED-SESSION");
			rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response, state } = rig.prompt("/watch");
			await first.reached;
			expect(await rig.steer("ANSWERED")).toEqual(INJECTED);
			first.release();
			await paused;
			if (fate === "dropped") {
				expect(await rig.steer("TAKEN")).toEqual(INJECTED);
				await last.reached;
				expect(await rig.steer("DROPPED")).toEqual(INJECTED);
			}
			trigger.release();
			last.release();
			await inHook.reached;
			await flush();
			// The client may send its next prompt as soon as this one is over.
			expect(state.settled).toBe(false);
			inHook.release();
			await switched;
			const end = response.then(
				({ stopReason }) => stopReason,
				() => "rejected",
			);
			expect(await end).toBe(fate === "dropped" ? "rejected" : "end_turn");
		},
	);

	it.each(["paused", "streaming"])(
		"delivers steers whose %s prompt is compacted while they are prepared",
		async when => {
			const first = heldReply("unused");
			const preparation = hold();
			const failed = async (): Promise<MockResponse> => {
				await first.wait();
				return { throw: "invalid provider parameter" };
			};
			const answers = ["answer", "answer", "answer", "answer"].map(answer => ({ content: [answer] }));
			const rig = await open(
				[{ content: ["earlier answer"] }, when === "paused" ? { content: ["initial"] } : failed, ...answers],
				{
					settings: { "compaction.keepRecentTokens": 1, "compaction.autoContinue": false, "retry.enabled": false },
					extension: pi => {
						pi.on("session_before_compact", ({ preparation: { firstKeptEntryId, tokensBefore } }) => ({
							compaction: { summary: "summary", firstKeptEntryId, tokensBefore, details: {} },
						}));
						pi.on("before_agent_start", async ({ prompt }) => {
							if (prompt.includes("STEER")) await preparation.wait();
						});
					},
				},
			);
			await rig.prompt("earlier").response;
			const job = rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response } = rig.prompt("start");
			await (when === "paused" ? paused : first.reached);
			expect(await rig.steer("STEER")).toEqual(INJECTED);
			expect((await rig.steer("FOLLOW-UP", "followUp")).outcome).toBe("injected");
			first.release();
			await preparation.reached;
			const compacted = rig.session.compact();
			await flush();
			preparation.release();
			await compacted;
			await rig.session.waitForIdle();
			job.release();
			expect((await response).stopReason).toBe("end_turn");
			expect(["STEER", "FOLLOW-UP", "JOB-RESULT"].map(needle => rig.modelSaw(needle))).toEqual([true, true, true]);
		},
	);

	/** `/draft-and-branch` drafts, then starts over from before the draft once `gate` lets it. */
	function draftAndBranch(gate: () => Promise<void>, waitForDraft: boolean) {
		const branched = Promise.withResolvers<void>();
		const extension = (pi: ExtensionAPI): void => {
			pi.registerCommand("draft-and-branch", {
				description: "Draft, then start over from before the draft",
				handler: async (_args, ctx) => {
					const drafted = pi.sendUserMessage("write a draft");
					if (waitForDraft) {
						await drafted;
						await ctx.waitForIdle();
					}
					await gate();
					const draft = ctx.sessionManager
						.getBranch()
						.find(entry => entry.type === "message" && entry.message.role === "user");
					await ctx.branch(draft!.id);
					branched.resolve();
				},
			});
		};
		return { extension, branched: branched.promise };
	}

	it("answers the steers a paused command took when it then moves to a new branch", async () => {
		const branch = hold();
		const command = draftAndBranch(branch.wait, true);
		const first = heldReply("first answer");
		const rig = await open([{ content: ["draft"] }, first.respond, { content: ["second answer"] }], command);
		rig.job("collector", "JOB-RESULT");
		const { response, state } = rig.prompt("/draft-and-branch");
		await branch.reached;
		const call = hold();
		const remove = rig.session.agent.addBeforeModelCallHook(async () => {
			remove();
			await call.wait();
		});
		// One is on its way to the model, one still queued.
		expect(await rig.steer("FIRST-STEER")).toEqual(INJECTED);
		await call.reached;
		expect(await rig.steer("SECOND-STEER")).toEqual(INJECTED);
		branch.release();
		await command.branched;
		call.release();
		await first.reached;
		await flush();
		expect(state.settled).toBe(false);
		first.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("first answer");
		expect([rig.delivered("FIRST-STEER"), rig.delivered("SECOND-STEER")]).toEqual([1, 1]);
	});

	it("takes and answers steers around a branch while the reply streams on", async () => {
		const draft = heldReply("draft");
		const branch = hold();
		const command = draftAndBranch(async () => {
			await draft.reached;
			await branch.wait();
		}, false);
		const hook = hold();
		const answers = ["answer", "answer", "answer"].map(answer => ({ content: [answer] }));
		const rig = await open([draft.respond, ...answers], {
			extension: pi => {
				command.extension(pi);
				pi.on("session_before_branch", async () => void (await hook.wait()));
			},
		});
		const { response } = rig.prompt("/draft-and-branch");
		await branch.reached;
		expect(await rig.steer("BEFORE-BRANCH")).toEqual(INJECTED);
		branch.release();
		await hook.reached;
		expect(await rig.steer("DURING-BRANCH")).toEqual(INJECTED);
		hook.release();
		await command.branched;
		expect(await rig.steer("AFTER-BRANCH")).toEqual(INJECTED);
		draft.release();
		expect((await response).stopReason).toBe("end_turn");
		expect(rig.streamed()).toContain("draft");
		expect(["BEFORE-BRANCH", "DURING-BRANCH", "AFTER-BRANCH"].map(steer => rig.delivered(steer))).toEqual([1, 1, 1]);
	});

	it("ends the wait for a steer another part of the session took off the queue", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["job answer"] }]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const drain = hold();
		const drained = rig.session.withQueueDrainPaused(() => drain.wait());
		const queued = jobQueued(rig.session);
		expect(await rig.steer("TAKEN-BACK")).toEqual(INJECTED);
		job.release();
		await queued;
		await flush();
		rig.session.clearQueue();
		drain.release();
		await drained;
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect(rig.streamed()).toContain("job answer");
		expect(rig.modelSaw("TAKEN-BACK")).toBe(false);
	});

	it("fails the prompt when a steer is taken off the queue while the prompt streams", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond]);
		const { response } = rig.prompt("start");
		await first.reached;
		expect(await rig.steer("TAKEN-BACK")).toEqual(INJECTED);
		rig.session.clearQueue();
		first.release();
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect(rig.streamed()).toContain("initial");
		expect(rig.modelSaw("TAKEN-BACK")).toBe(false);
	});

	it("does not show an error that a retry recovers from", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["steered answer"] }], {
			settings: { "retry.enabled": true, "retry.baseDelayMs": 1 },
		});
		rig.job("collector", "JOB-RESULT");
		let paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const remove = rig.session.agent.addBeforeModelCallHook(() => {
			remove();
			throw new Error("503 service unavailable: overloaded");
		});
		paused = rig.paused();
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await paused;
		expect(rig.events.some(event => event.type === "auto_retry_start")).toBe(true);
		expect(rig.streamed()).toBe("initial\nsteered answer");
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await response).stopReason).toBe("end_turn");
	});

	// `injected` ties the message to that prompt: once it ends, the message goes with it.
	it.each(["paused", "streaming"] as const)(
		"drops a steer admitted while %s when its prompt is cancelled before the model took it",
		async phase => {
			const first = heldReply("initial");
			const rig = await open([first.respond, { content: ["next answer"] }]);
			rig.job("collector", "JOB-RESULT");
			const paused = rig.paused();
			const { response } = rig.prompt("start");
			await first.reached;
			const resume = holdResume(rig.session);
			if (phase === "paused") {
				first.release();
				await paused;
			}
			expect(await rig.steer("CANCELLED-STEER")).toEqual(INJECTED);
			if (phase === "paused") await resume.reached;
			await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
			resume.release();
			first.release();
			expect((await response).stopReason).toBe("cancelled");
			rig.manager.cancel("collector", { ownerId: OWNER });
			expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
			expect([rig.modelSaw("CANCELLED-STEER"), rig.session.agent.hasQueuedMessages()]).toEqual([false, false]);
		},
	);

	it("drops a cancelled steer that was on its way to the model when an advisor's note was queued", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const call = hold();
		const remove = rig.session.agent.addBeforeModelCallHook(async () => {
			remove();
			await call.wait();
		});
		expect(await rig.steer("CANCELLED-STEER")).toEqual(INJECTED);
		await call.reached;
		await rig.session.sendCustomMessage(
			{
				customType: "advisor",
				content: "check the build",
				display: true,
				attribution: "agent",
				details: { notes: [{ note: "check the build", severity: "concern" }] },
			},
			{ deliverAs: "steer", triggerTurn: true },
		);
		const cancelled = rig.acp.cancel({ sessionId: rig.sessionId });
		call.release();
		await cancelled;
		expect((await response).stopReason).toBe("cancelled");
		rig.manager.cancel("collector", { ownerId: OWNER });
		await rig.prompt("next").response;
		expect([rig.delivered("CANCELLED-STEER"), rig.modelSaw("CANCELLED-STEER")]).toEqual([0, false]);
	});

	it("keeps a cancelled steer from a turn an extension starts when the cancel pauses the goal", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond, { content: ["handover"] }, { content: ["spare"] }], {
			extension: pi =>
				pi.on("goal_updated", async event => {
					if (event.goal?.status === "paused") await pi.sendUserMessage("WRITE-HANDOVER");
				}),
		});
		await rig.session.goalRuntime.createGoal({ objective: "finish the migration" });
		const { response } = rig.prompt("start");
		await first.reached;
		expect(await rig.steer("CANCELLED-STEER")).toEqual(INJECTED);
		const cancelled = rig.acp.cancel({ sessionId: rig.sessionId });
		first.release();
		await cancelled;
		expect((await response).stopReason).toBe("cancelled");
		await rig.session.waitForIdle();
		expect([rig.modelSaw("WRITE-HANDOVER"), rig.modelSaw("CANCELLED-STEER")]).toEqual([true, false]);
	});

	it("drops a cancelled prompt's steer even when a failed session switch restores the queue", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const drain = hold();
		const drained = rig.session.withQueueDrainPaused(() => drain.wait());
		expect(await rig.steer("CANCELLED-STEER")).toEqual(INJECTED);
		const loading = hold();
		vi.spyOn(rig.sessionManager, "setSessionFile").mockImplementationOnce(async () => {
			await loading.wait();
			throw new Error("load failed");
		});
		const switched = rig.session.switchSession(harnessDir().join("other.jsonl")).then(
			() => "switched",
			(error: Error) => error.message,
		);
		await loading.reached;
		expect(rig.session.heldQueuedMessages.size).toBe(1);
		await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
		expect((await response).stopReason).toBe("cancelled");
		loading.release();
		expect(await switched).toBe("load failed");
		drain.release();
		await drained;
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect(rig.session.agent.hasQueuedMessages()).toBe(false);
		await rig.prompt("next").response;
		expect(rig.modelSaw("CANCELLED-STEER")).toBe(false);
	});

	it("rejects, not cancels, when an interrupt from inside the session stops the turn a follow-up waits for", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond, { content: ["next answer"] }]);
		const { response } = rig.prompt("start");
		await first.reached;
		expect(await rig.steer("INTERRUPTED", "followUp")).toEqual({ outcome: "injected", queue: "followUp" });
		const aborting = rig.session.abort({ reason: USER_INTERRUPT_LABEL });
		first.release();
		await aborting;
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("INTERRUPTED")).toBe(false);
	});

	it("drops a cancelled follow-up also after a steer that could not be prepared", async () => {
		const preparation = hold();
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }], {
			extension: pi =>
				pi.on("before_agent_start", async event => {
					if (event.prompt === "CANCELLED") await preparation.wait();
				}),
		});
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		breakPreparation(rig.session, "BROKEN");
		const call = hold();
		const remove = rig.session.agent.addBeforeModelCallHook(async () => {
			remove();
			await call.wait();
		});
		expect((await rig.steer("CANCELLED", "followUp")).outcome).toBe("injected");
		await preparation.reached;
		expect(await rig.steer("BROKEN")).toEqual(INJECTED);
		preparation.release();
		await call.reached;
		const cancelled = rig.acp.cancel({ sessionId: rig.sessionId });
		call.release();
		await cancelled;
		expect((await response).stopReason).toBe("cancelled");
		rig.manager.cancel("collector", { ownerId: OWNER });
		await rig.prompt("next").response;
		expect([rig.delivered("CANCELLED"), rig.modelSaw("CANCELLED")]).toEqual([0, false]);
	});

	it("delivers a steer behind one whose extension keeps changing the system prompt", async () => {
		const preparation = hold();
		const tools = ["old_tool", "new_tool"].map(name => ({
			name,
			label: name,
			description: name,
			parameters: { type: "object" as const, properties: {} },
			execute: async () => ({ content: [], details: {} }),
		}));
		let attempts = 0;
		const opened: { session?: AgentSession } = {};
		const rig = await open([{ content: ["initial"] }, { content: ["good answer"] }, { content: ["job answer"] }], {
			tools,
			config: {
				toolRegistry: new Map(tools.map(tool => [tool.name, tool])),
				builtInToolNames: tools.map(tool => tool.name),
				rebuildSystemPrompt: async names => ({ systemPrompt: [`tools:${names.join(",")}`] }),
			},
			extension: pi =>
				pi.on("before_agent_start", async event => {
					if (event.prompt === "BROKEN" && ++attempts <= 3) {
						await preparation.wait();
						await opened.session?.setActiveToolsByName([attempts % 2 === 1 ? "new_tool" : "old_tool"]);
					}
					return { systemPrompt: [...event.systemPrompt, "extra"] };
				}),
		});
		opened.session = rig.session;
		await rig.session.setActiveToolsByName(["old_tool"]);
		const job = rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		expect(await rig.steer("BROKEN")).toEqual(INJECTED);
		await preparation.reached;
		expect(await rig.steer("GOOD")).toEqual(INJECTED);
		preparation.release();
		await rig.session.waitForIdle();
		expect([rig.modelSaw("BROKEN"), rig.modelSaw("GOOD")]).toEqual([false, true]);
		job.release();
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect(rig.modelSaw("JOB-RESULT")).toBe(true);
	});

	it("fails the prompt when an interrupt from inside the session keeps an admitted follow-up from running", async () => {
		const rig = await open([{ content: ["initial"] }, { content: ["next answer"] }]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		const resume = holdResume(rig.session);
		expect(await rig.steer("INTERRUPTED", "followUp")).toEqual({ outcome: "injected", queue: "followUp" });
		await resume.reached;
		// An extension's interrupt, not the client's cancel: the prompt is still the client's to hear from.
		const aborting = rig.session.abort({ reason: USER_INTERRUPT_LABEL });
		resume.release();
		await aborting;
		await expect(response).rejects.toMatchObject({ code: -32603 });
		rig.manager.cancel("collector", { ownerId: OWNER });
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("INTERRUPTED")).toBe(false);
	});

	it("does not leave the prompt open when that interrupt happens while the queue is held", async () => {
		const first = heldReply("initial");
		const rig = await open([first.respond, { content: ["next answer"] }]);
		const { response } = rig.prompt("start");
		await first.reached;
		expect(await rig.steer("INTERRUPTED", "followUp")).toEqual({ outcome: "injected", queue: "followUp" });
		const aborting = rig.session.withQueueDrainPaused(() => rig.session.abort({ reason: USER_INTERRUPT_LABEL }));
		first.release();
		await aborting;
		await expect(response).rejects.toMatchObject({ code: -32603 });
		expect((await rig.prompt("next").response).stopReason).toBe("end_turn");
		expect(rig.modelSaw("INTERRUPTED")).toBe(false);
	});

	it("cancels the prompt an admitted steer resumed, without another turn", async () => {
		const steered = heldReply("steered answer");
		const rig = await open([{ content: ["initial"] }, steered.respond]);
		rig.job("collector", "JOB-RESULT");
		const paused = rig.paused();
		const { response } = rig.prompt("start");
		await paused;
		expect(await rig.steer("CHANGE-DIRECTION")).toEqual(INJECTED);
		await steered.reached;
		await rig.client.notify("session/cancel", { sessionId: rig.sessionId });
		steered.release();
		expect((await response).stopReason).toBe("cancelled");
		await rig.session.waitForIdle();
		expect([rig.mock.calls.length, rig.session.isRunActive]).toEqual([2, false]);
	});
});
