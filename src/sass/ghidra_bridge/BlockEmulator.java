package sass;

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.Map;

import ghidra.app.util.PseudoInstruction;
import ghidra.pcode.emu.BytesPcodeThread;
import ghidra.pcode.emu.PcodeEmulator;
import ghidra.pcode.emu.PcodeThread;
import ghidra.pcode.emu.SleighInstructionDecoder;
import ghidra.pcode.emu.ThreadPcodeExecutorState;
import ghidra.pcode.exec.PcodeExecutorState;
import ghidra.pcode.exec.PcodeExecutorStatePiece.Reason;
import ghidra.pcode.exec.PcodeProgram;
import ghidra.pcode.exec.SuspendedPcodeExecutionException;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSpace;
import ghidra.program.model.lang.Language;
import ghidra.program.model.lang.RegisterValue;

/** One thread block: memory spaces are shared by its threads, except per-thread local memory. */
public class BlockEmulator extends PcodeEmulator {
	private PcodeExecutorState<byte[]> global;

	public static boolean advance(PcodeThread<byte[]> thread) {
		try {
			if (thread.getFrame() == null) {
				thread.stepPcodeOp();
			}
			thread.finishInstruction();
			return true;
		}
		catch (SuspendedPcodeExecutionException error) {
			// JPype's synthetic exception frames retain Python callers and their executors.
			return false;
		}
	}

	private record Key(Address pc, RegisterValue context, long low, long high) {}
	private record Decoded(PseudoInstruction instruction, PcodeProgram program) {}
	private final Map<Key, Decoded> cache;

	public static Map<Key, Decoded> newCache() {
		return new HashMap<>();
	}

	public BlockEmulator(Language language, PcodeExecutorState<byte[]> global, Map<Key, Decoded> cache) {
		super(language);
		this.global = global;
		this.cache = cache;
	}

	// A launch's lanes share decoded SASS, never execution frames. Check all 16 bytes
	// on every fetch since separate lanes may have different memory at the same PC.
	private class Decoder extends SleighInstructionDecoder {
		private final PcodeExecutorState<byte[]> memory;
		private Decoded last;

		Decoder(Language language, PcodeExecutorState<byte[]> memory) {
			super(language, memory);
			this.memory = memory;
		}

		@Override
		public PseudoInstruction decodeInstruction(Address pc, RegisterValue context) {
			var bytes = ByteBuffer.wrap(memory.getVar(pc, 16, false, Reason.EXECUTE_DECODE));
			var key = new Key(pc, context, bytes.getLong(), bytes.getLong());
			last = cache.computeIfAbsent(key, k -> {
				block = null;
				var ins = super.decodeInstruction(pc, context);
				return new Decoded(ins, PcodeProgram.fromInstruction(ins));
			});
			lengthWithDelays = last.instruction().getLength();
			return last.instruction();
		}

		@Override
		public PseudoInstruction getLastInstruction() {
			return last == null ? null : last.instruction();
		}
	}

	@Override
	protected PcodeExecutorState<byte[]> createSharedState() {
		PcodeExecutorState<byte[]> block = super.createSharedState();
		return global == null ? block : new ThreadPcodeExecutorState<>(global, block) {
			@Override
			protected boolean isThreadLocalSpace(AddressSpace space) {
				return space.getName().equals("shared");
			}
		};
	}

	@Override
	protected BytesPcodeThread createThread(String name) {
		return new BytesPcodeThread(name, this) {
			@Override
			protected Decoder createInstructionDecoder(PcodeExecutorState<byte[]> shared) {
				return new Decoder(language, shared);
			}

			@Override
			protected void beginInstructionOrInject() {
				if (getInject(getCounter()) != null) {
					super.beginInstructionOrInject();
					return;
				}
				var fetch = (Decoder) decoder;
				instruction = fetch.decodeInstruction(getCounter(), getContext());
				frame = executor.begin(fetch.last.program());
			}

			@Override
			protected ThreadPcodeExecutorState<byte[]> createThreadState(PcodeExecutorState<byte[]> shared,
					PcodeExecutorState<byte[]> local) {
				return new ThreadPcodeExecutorState<>(shared, local) {
					@Override
					protected boolean isThreadLocalSpace(AddressSpace space) {
						return super.isThreadLocalSpace(space) || space.getName().equals("localmem");
					}
				};
			}
		};
	}
}
