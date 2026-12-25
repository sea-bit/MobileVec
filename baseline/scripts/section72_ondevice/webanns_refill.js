window.prefillWasm = async function(wasmBytes=500000*4*768) {
  const w = GWRAG.wragInstance;
  await w.setParams({wasmMemory: wasmBytes});
  status("prefill");
  const response = await get("base.fvecs");
  const reader = response.body.getReader();
  let tail = new Uint8Array(), row = 129*4, id = 0;
  while (id < stats.n) {
    const {value, done} = await reader.read();
    if (done) throw Error("Short base input during cache prefill");
    const b = new Uint8Array(tail.length + value.length);
    b.set(tail); b.set(value,tail.length);
    const v = new DataView(b.buffer);
    let off = 0;
    for (; off+row <= b.length && id < stats.n; off += row) {
      if (v.getInt32(off,true) !== 128) throw Error("Invalid vector");
      const x = new Float32Array(b.buffer.slice(off+4,off+row));
      w.hnswInstance.insertSkipIndex(id,x,-1);
      ++id;
    }
    tail = b.slice(off);
    if (id % 8192 < value.length / row + 1) status("prefill",{cached_put_count:id});
  }
  await reader.cancel().catch(() => {});
  const cached = await w.hnswInstance.getCacheSize();
  const threshold = await w.hnswInstance.getItemsThreshold();
  status("prefill_done", {wasmMiB: wasmBytes/1048576, wasm_cache_limit_bytes:wasmBytes,
    bytes_f32_resident:id*512, cached_wasm_vectors:cached, cached_wasm_capacity:threshold,
    cached_put_count:id});
  return {...stats};
};
