package kvcodec

import (
	"fmt"
	"math/rand/v2"
	"os"
	"strings"
	"testing"
)

var tableShapes = []struct {
	name               string
	layers, heads, dim int
}{
	{"24 layers, 2 heads, 64 dim", 24, 2, 64},
	{"28 layers, 2 heads, 128 dim", 28, 2, 128},
}

// TestTable prints size, speed and numeric error for every codec as a
// Markdown table. It is skipped unless KVCODEC_TABLE=1:
//
//	KVCODEC_TABLE=1 go test -run TestTable -v ./internal/adapters/outbound/kvcodec
//
// The tensors are synthetic float32 data (see synth). Speed is megabytes of
// float32 tensor data per second on one core.
func TestTable(t *testing.T) {
	if os.Getenv("KVCODEC_TABLE") == "" {
		t.Skip("set KVCODEC_TABLE=1 to print the table")
	}
	var out strings.Builder
	for _, sh := range tableShapes {
		fp := testFP(sh.layers, sh.heads, sh.dim)
		fmt.Fprintf(&out, "\n%s\n\n", sh.name)
		out.WriteString("| codec | B/token at 16 tokens | at 64 | at 256 | encode MB/s | decode MB/s | max abs error | RMS error | RMS error / RMS value |\n")
		out.WriteString("|---|---|---|---|---|---|---|---|---|\n")
		for _, c := range codecs() {
			fmt.Fprintf(&out, "| %s |", c.Name())
			for _, tokens := range []int{16, 64, 256} {
				seg := synth(rand.New(rand.NewPCG(41, 42)), fp, tokens, realistic)
				fmt.Fprintf(&out, " %d |", len(mustEncode(t, c, seg))/tokens)
			}
			const tokens = 256
			seg := synth(rand.New(rand.NewPCG(41, 42)), fp, tokens, realistic)
			raw := int64(4 * 2 * sh.layers * sh.heads * sh.dim * tokens)
			blob := mustEncode(t, c, seg)
			enc := testing.Benchmark(func(b *testing.B) {
				b.SetBytes(raw)
				for i := 0; i < b.N; i++ {
					if _, err := c.Encode(seg); err != nil {
						b.Fatal(err)
					}
				}
			})
			dec := testing.Benchmark(func(b *testing.B) {
				b.SetBytes(raw)
				for i := 0; i < b.N; i++ {
					if _, err := c.Decode(blob); err != nil {
						b.Fatal(err)
					}
				}
			})
			got, err := c.Decode(blob)
			if err != nil {
				t.Fatal(err)
			}
			s := compare(seg, got)
			mbps := func(r testing.BenchmarkResult) float64 {
				return float64(raw) * float64(r.N) / r.T.Seconds() / 1e6
			}
			fmt.Fprintf(&out, " %.0f | %.0f | %.3g | %.3g | %.3g |\n", mbps(enc), mbps(dec), s.max, s.rms, s.relRMS)
		}
	}
	t.Log(out.String())
}

func BenchmarkCodec(b *testing.B) {
	for _, sh := range tableShapes {
		fp := testFP(sh.layers, sh.heads, sh.dim)
		const tokens = 256
		seg := synth(rand.New(rand.NewPCG(41, 42)), fp, tokens, realistic)
		raw := int64(4 * 2 * sh.layers * sh.heads * sh.dim * tokens)
		for _, c := range codecs() {
			blob := mustEncode(b, c, seg)
			b.Run(fmt.Sprintf("%dx%dx%d/%s/encode", sh.layers, sh.heads, sh.dim, c.Name()), func(b *testing.B) {
				b.SetBytes(raw)
				b.ReportMetric(float64(len(blob))/tokens, "B/token")
				for i := 0; i < b.N; i++ {
					if _, err := c.Encode(seg); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(fmt.Sprintf("%dx%dx%d/%s/decode", sh.layers, sh.heads, sh.dim, c.Name()), func(b *testing.B) {
				b.SetBytes(raw)
				for i := 0; i < b.N; i++ {
					if _, err := c.Decode(blob); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
