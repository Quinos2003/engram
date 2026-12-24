package domain

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
)

// Fingerprint identifies everything a KV segment depends on. A segment is
// only valid for the exact model that produced it, so any field changing
// makes old segments unusable and they are rebuilt from text.
type Fingerprint struct {
	Model     string // model name, e.g. "Qwen/Qwen2.5-1.5B-Instruct"
	Revision  string // weights revision or content hash
	Tokenizer string // tokenizer content hash
	Prefix    string // hash of the shared prompt prefix segments are encoded after
	DType     string // dtype the model ran in when it produced the KV, e.g. "float16"
	Positions string // position scheme and its parameters, e.g. "rope:1000000"
	Layers    int
	KVHeads   int
	HeadDim   int
}

// Key is a stable hex digest of the fingerprint. Fields are length-prefixed
// so no two fingerprints share an encoding.
func (f Fingerprint) Key() string {
	h := sha256.New()
	var n [8]byte
	str := func(s string) {
		binary.BigEndian.PutUint64(n[:], uint64(len(s)))
		h.Write(n[:])
		h.Write([]byte(s))
	}
	num := func(v int) {
		binary.BigEndian.PutUint64(n[:], uint64(v))
		h.Write(n[:])
	}
	str("engram/fingerprint/v2")
	str(f.Model)
	str(f.Revision)
	str(f.Tokenizer)
	str(f.Prefix)
	str(f.DType)
	str(f.Positions)
	num(f.Layers)
	num(f.KVHeads)
	num(f.HeadDim)
	return hex.EncodeToString(h.Sum(nil))
}

// Validate rejects a fingerprint that cannot describe a real model. Without
// it a zero KVHeads would make every tensor size check pass on empty data.
func (f Fingerprint) Validate() error {
	if f.Model == "" || f.DType == "" || f.Positions == "" {
		return fmt.Errorf("engram: fingerprint is missing model, dtype or positions")
	}
	if f.Layers <= 0 || f.KVHeads <= 0 || f.HeadDim <= 0 {
		return fmt.Errorf("engram: fingerprint has layers=%d kv_heads=%d head_dim=%d", f.Layers, f.KVHeads, f.HeadDim)
	}
	return nil
}
