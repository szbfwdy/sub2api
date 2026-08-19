package service

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestGenericCompactionEncodeDecodeRoundTrip(t *testing.T) {
	cases := []string{"", "hello", "多模态摘要: <summary>中文 & 内容</summary>"}
	for i, in := range cases {
		enc := encodeGenericCompactionContent(in)
		if !isSelfProducedCompactionEnc(enc) {
			t.Fatalf("case %d: marker missing on %q", i, enc)
		}
		out, ok := decodeGenericCompactionContent(enc)
		if !ok {
			t.Fatalf("case %d: decode failed for %q", i, enc)
		}
		if out != in {
			t.Fatalf("case %d: roundtrip mismatch want %q got %q", i, in, out)
		}
	}
	// A non-self-produced opaque blob (real upstream passthrough) must NOT decode.
	if _, ok := decodeGenericCompactionContent("EVwgZGlzY3JldA=="); ok {
		t.Fatalf("opaque blob must not decode as self-produced")
	}
	if isSelfProducedCompactionEnc("EVwgZGlzY3JldA==") {
		t.Fatalf("opaque blob must not be recognized")
	}
}

func TestBuildGenericCompactRequestBody(t *testing.T) {
	in := map[string]any{
		"model": "deepseek-chat",
		"input": []any{
			map[string]any{"type": "message", "role": "user",
				"content": []any{map[string]any{"type": "input_text", "text": "fix the bug"}}},
			map[string]any{"type": "message", "role": "assistant",
				"content": []any{map[string]any{"type": "output_text", "text": "ok done"}}},
		},
		"tools":  []any{map[string]any{"type": "function", "name": "x"}},
		"stream": true,
	}
	body, _ := json.Marshal(in)
	out, err := buildGenericCompactRequestBody(body)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode out: %v", err)
	}
	if got["store"] != false {
		t.Fatalf("store must be false, got %v", got["store"])
	}
	if got["stream"] != false {
		t.Fatalf("stream must be false, got %v", got["stream"])
	}
	if got["tool_choice"] != "none" {
		t.Fatalf("tool_choice must be none, got %v", got["tool_choice"])
	}
	if _, ok := got["previous_response_id"]; ok {
		t.Fatalf("previous_response_id must be deleted")
	}
	input, _ := got["input"].([]any)
	if len(input) != 3 {
		t.Fatalf("expected 3 input items, got %d", len(input))
	}
	last, _ := input[2].(map[string]any)
	if last["role"] != "user" {
		t.Fatalf("last item must be user summary prompt, got role=%v", last["role"])
	}
	if !strings.Contains(genericCompactSummaryPrompt, "<summary>") {
		t.Fatalf("sanity: prompt lost")
	}
}

func TestConvertGenericResponseToOpenAICompact(t *testing.T) {
	resp := map[string]any{
		"status": "in_progress",
		"output": []any{
			map[string]any{"type": "message", "role": "assistant",
				"content": []any{
					map[string]any{"type": "output_text", "text": "<summary>Section 1: X done</summary>"},
				}},
		},
		"output_text": "<summary>Section 1: X done</summary>",
	}
	body, _ := json.Marshal(resp)
	out, err := convertGenericResponseToOpenAICompact(body)
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode out: %v", err)
	}
	if got["status"] != "completed" {
		t.Fatalf("status must be completed, got %v", got["status"])
	}
	if _, ok := got["output_text"]; ok {
		t.Fatalf("output_text must be removed")
	}
	items, _ := got["output"].([]any)
	if len(items) != 1 {
		t.Fatalf("expected single compaction item, got %d", len(items))
	}
	item, _ := items[0].(map[string]any)
	if item["type"] != "compaction" {
		t.Fatalf("expected compaction type, got %v", item["type"])
	}
	if !strings.HasPrefix(stringValue(item["encrypted_content"]), genericCompactEncodedPrefix) {
		t.Fatalf("encrypted_content must be self-produced")
	}
	summary, _ := item["summary"].([]any)
	if len(summary) == 0 {
		t.Fatalf("summary field must be present")
	}
	// Verify the encoded blob decodes back to the summary text.
	dec, ok := decodeGenericCompactionContent(stringValue(item["encrypted_content"]))
	if !ok || !strings.Contains(dec, "Section 1") {
		t.Fatalf("encoded payload did not roundtrip: dec=%q ok=%v", dec, ok)
	}
}

func TestConvertGenericResponseNoSummary(t *testing.T) {
	resp := map[string]any{"status": "completed", "output": []any{}}
	body, _ := json.Marshal(resp)
	if _, err := convertGenericResponseToOpenAICompact(body); err == nil {
		t.Fatalf("expected error when summary text is missing")
	}
}

func TestConvertOpenAICompactInputsForGeneric_SelfProduced(t *testing.T) {
	summary := "<summary>prior context here</summary>"
	enc := encodeGenericCompactionContent(summary)
	body := map[string]any{
		"model": "deepseek-chat",
		"input": []any{
			map[string]any{"type": "message", "role": "user",
				"content": []any{map[string]any{"type": "input_text", "text": "continue"}}},
			map[string]any{"type": "compaction", "encrypted_content": enc,
				"summary": []any{map[string]any{"type": "summary_text", "text": summary}}},
		},
	}
	raw, _ := json.Marshal(body)
	out, err := convertOpenAICompactInputsForGeneric(raw)
	if err != nil {
		t.Fatalf("convert inputs: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	items, _ := got["input"].([]any)
	// user message retained + a generated summary message; the compaction item is replaced.
	if len(items) != 2 {
		t.Fatalf("expected 2 input items after expansion, got %d", len(items))
	}
	last, _ := items[1].(map[string]any)
	conv := ""
	if content, ok := last["content"].([]any); ok {
		if part, _ := content[0].(map[string]any); part != nil {
			conv = stringValue(part["text"])
		}
	}
	if !strings.Contains(conv, "<conversation_summary>") || !strings.Contains(conv, summary) {
		t.Fatalf("summary not expanded into message: %q", conv)
	}
}

func TestConvertOpenAICompactInputsForGeneric_NativeBlob(t *testing.T) {
	// An upstream-native opaque blob: forbidden to decode; it is preserved and
	// its visible summary is carried forward as a plain message.
	body := map[string]any{
		"model": "deepseek-chat",
		"input": []any{
			map[string]any{"type": "compaction", "encrypted_content": "EVwgZGlzY3JldA==",
				"summary": []any{map[string]any{"type": "summary_text", "text": "native vis"}}},
		},
	}
	raw, _ := json.Marshal(body)
	out, err := convertOpenAICompactInputsForGeneric(raw)
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	// changed must be true (summary carried forward) -> re-marshaled object.
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	items, _ := got["input"].([]any)
	if len(items) != 2 {
		t.Fatalf("expected native blob preserved + summary message, got %d", len(items))
	}
	// First item must still be the original opaque compaction item.
	first, _ := items[0].(map[string]any)
	if first["type"] != "compaction" || stringValue(first["encrypted_content"]) != "EVwgZGlzY3JldA==" {
		t.Fatalf("opaque blob must be preserved verbatim, got %v", first)
	}
}

func TestEmulatedCompactionBridgedSSEHasCompactionItem(t *testing.T) {
	// The emulation converts an ordinary chat reply into a compaction response; the
	// shared compact SSE bridge (writeOpenAICompactSSEBridge via
	// buildOpenAICompactSSEPayload) must emit that compaction item as
	// response.output_item.done plus response.completed, matching the native
	// compact wire that a streaming remote-compaction v2 client expects.
	resp := map[string]any{
		"id":     "chatcmpl-x",
		"status": "completed",
		"output": []any{
			map[string]any{"type": "message", "role": "assistant",
				"content": []any{map[string]any{"type": "output_text", "text": "<summary>emu</summary>"}}},
		},
		"output_text": "<summary>emu</summary>",
		"usage":       map[string]any{"input_tokens": 10.0, "output_tokens": 5.0, "total_tokens": 15.0},
	}
	body, _ := json.Marshal(resp)
	converted, err := convertGenericResponseToOpenAICompact(body)
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	sse, ok := buildOpenAICompactSSEPayload(converted)
	if !ok {
		t.Fatalf("buildOpenAICompactSSEPayload returned false for converted compaction response")
	}
	s := string(sse)
	for _, want := range []string{
		"event: response.output_item.done",
		"event: response.completed",
		`"type":"compaction"`,
		`"encrypted_content":"s2a1:`,
		`"output_index":0`,
	} {
		if !strings.Contains(s, want) {
			t.Fatalf("bridged SSE missing %q in:\n%s", want, s)
		}
	}
	// A streaming /responses wire must not carry the chat-completions [DONE] marker
	// and must surface the compaction item rather than the original plain message.
	if strings.Contains(s, "data: [DONE]") {
		t.Fatalf("bridged SSE must not contain a chat-completions [DONE] marker:\n%s", s)
	}
	if strings.Contains(s, `"type":"message"`) {
		t.Fatalf("bridged SSE must carry a compaction item, not a plain message:\n%s", s)
	}
}

func TestBuildGenericCompactRequestBodyStripsCompactionTrigger(t *testing.T) {
	in := map[string]any{
		"model": "deepseek-v4-flash",
		"input": []any{
			map[string]any{"type": "message", "role": "user",
				"content": []any{map[string]any{"type": "input_text", "text": "ctx"}}},
			map[string]any{"type": "compaction_trigger"},
		},
		"stream": true,
	}
	body, _ := json.Marshal(in)
	out, err := buildGenericCompactRequestBody(body)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got["stream"] != false {
		t.Fatalf("stream must be forced false, got %v", got["stream"])
	}
	items, _ := got["input"].([]any)
	if len(items) != 2 {
		t.Fatalf("expected user ctx + summary prompt (trigger stripped), got %d items", len(items))
	}
	for _, raw := range items {
		if it, _ := raw.(map[string]any); it != nil && stringValue(it["type"]) == "compaction_trigger" {
			t.Fatalf("compaction_trigger must be stripped")
		}
	}
}
