package lsm

import (
	"errors"
	"fmt"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestBloomHasNoFalseNegatives(t *testing.T) {
	var hashes []uint64
	for i := 0; i < 2000; i++ {
		hashes = append(hashes, hashID(fmt.Sprintf("id-%d", i)))
	}
	b, err := decodeBloom(newBloom(hashes).encode())
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2000; i++ {
		if !b.mayContain(fmt.Sprintf("id-%d", i)) {
			t.Fatalf("id-%d reported absent", i)
		}
	}
	miss := 0
	for i := 0; i < 2000; i++ {
		if b.mayContain(fmt.Sprintf("other-%d", i)) {
			miss++
		}
	}
	if miss > 100 { // 10 bits per key should give about 1%
		t.Errorf("%d of 2000 absent ids reported present", miss)
	}
}

func TestBloomSmallAndBadInput(t *testing.T) {
	b := newBloom([]uint64{hashID("only")})
	if !b.mayContain("only") {
		t.Fatal("single id reported absent")
	}
	if _, err := decodeBloom([]byte{1, 0, 0}); !errors.Is(err, domain.ErrCorrupt) {
		t.Errorf("short filter: %v", err)
	}
	if _, err := decodeBloom([]byte{0, 0, 0, 0, 1}); !errors.Is(err, domain.ErrCorrupt) {
		t.Errorf("zero hashes: %v", err)
	}
}
