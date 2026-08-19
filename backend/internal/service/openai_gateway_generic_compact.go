package service

import (
	"context"
	"encoding/base64"

	"encoding/json"
	"fmt"
	"github.com/Wei-Shaw/sub2api/internal/config"
	"strings"

	"github.com/google/uuid"
)

// genericCompactResponseFlagKey marks a /responses/compact request whose body
// was rewritten by buildGenericCompactRequestBody, so the response path can map
// the ordinary chat/completions reply back to an OpenAI compaction item.
const genericCompactResponseFlagKey = "openai_generic_compact_active"

// openAIRemoteCompactionEmulationModeOff disables gateway-side compaction
// emulation; compact requests keep routing by account native compact capability.
const openAIRemoteCompactionEmulationModeOff = "off"

// openAIRemoteCompactionEmulationModeGeneric routes compact requests for models
// in the configured allow-list to a gateway-implemented summary loop, decoupled
// from whether the upstream model has a native /responses/compact endpoint.
const openAIRemoteCompactionEmulationModeGeneric = "generic"

// IsRemoteCompactionEmulationForModel is the exported, request-time entry point used
// by the handler/scheduler to decide whether a compact request for this model is
// handled by the gateway's self-implemented loop (and therefore must NOT be
// rejected at account selection for lacking native compact capability).
//
// It reads effective settings (DB-first, falling back to env/yaml) on each
// request, mirroring image input fallback, so admin changes take effect live.
func (s *OpenAIGatewayService) IsRemoteCompactionEmulationForModel(ctx context.Context, model string) bool {
	if s == nil {
		return false
	}
	if s.settingService != nil {
		if eff, err := s.settingService.GetRemoteCompactionEmulationEffectiveSettings(ctx); err == nil && eff != nil && eff.Mode == openAIRemoteCompactionEmulationModeGeneric {
			return remoteCompactionEmulationModelMatch(model, eff.Models)
		}
	}
	// 兜底：直接使用环境变量配置。
	effective := defaultRemoteCompactionEmulationSettingsFromCfg(s.cfg)
	if effective.Mode != openAIRemoteCompactionEmulationModeGeneric {
		return false
	}
	return remoteCompactionEmulationModelMatch(model, effective.Models)
}

// defaultRemoteCompactionEmulationSettingsFromCfg builds effective settings from
// env/yaml config when no DB setting is configured.
func defaultRemoteCompactionEmulationSettingsFromCfg(cfg *config.Config) RemoteCompactionEmulationSettings {
	out := RemoteCompactionEmulationSettings{}
	if cfg == nil {
		return out
	}
	if strings.ToLower(strings.TrimSpace(cfg.Gateway.RemoteCompactionEmulation)) == openAIRemoteCompactionEmulationModeGeneric {
		out.Mode = openAIRemoteCompactionEmulationModeGeneric
	}
	out.Models = strings.TrimSpace(cfg.Gateway.RemoteCompactionEmulationModels)
	return out
}

// remoteCompactionEmulationModelMatch applies the same CSV / substring / glob
// matcher used by image input fallback. Empty allow-list means "all models".
func remoteCompactionEmulationModelMatch(model, modelsCSV string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	if model == "" {
		return false
	}
	modelsCSV = strings.TrimSpace(modelsCSV)
	if modelsCSV == "" {
		return true
	}
	return modelMatchesImageInputFallbackModels(model, modelsCSV)
}

// genericCompactEncodedPrefix marks encrypted_content values that sub2api itself
// produced for the generic (self-consistent) compaction fallback. Sub2api
// recognizes and decodes its own blobs on later turns, while upstream-native
// opaque tokens from real OpenAI passthrough are left untouched so that path
// keeps working unchanged.
const genericCompactEncodedPrefix = "s2a1:"

// genericCompactSummaryPrompt asks an ordinary chat model (one whose upstream
// has no native /responses/compact endpoint) to produce a faithful handoff
// summary. The successor assistant only sees retained recent context plus this
// summary, so it must capture everything needed to continue. It is a trimmed,
// self-contained variant of the OpenAI compaction prompt: keep it tight so it
// fits, because a focused summary that fits is more useful than an exhaustive
// one that gets cut off.
const genericCompactSummaryPrompt = `Your task is to produce a faithful, concise summary of the conversation so far so that a successor assistant can continue the work seamlessly after earlier turns are discarded. The successor will see only the user's latest message and a few recent items plus this summary. Capture what is needed to continue — the user's explicit requests and intent, your most recent actions, key technical details, file paths, commands, configuration, and architectural decisions — but be economical: prefer tight prose and short references over long verbatim dumps, and do not pad.

CRITICAL: If earlier turns include a prior compaction summary (marked with <conversation_summary> tags), treat it as authoritative for the early history and carry its still-relevant information forward into your new summary so nothing important is lost across successive compactions.

Think through the conversation before writing; do NOT emit a separate analysis block. Output the final summary inside a single <summary>...</summary> block, organized into these numbered sections. Include every section heading even if a section is empty (write "None" in that case):

1. Primary Request and Intent: All of the user's explicit requests and their underlying intent, in detail. Preserve nuance, constraints, scope boundaries, and stated preferences.
2. Key Technical Concepts: Important technologies, languages, frameworks, libraries, tools, and patterns discussed or relied upon.
3. Files and Code Sections: Every file examined, created, or modified. For each, give the full path, why it matters, and the relevant code — include full snippets of any code you wrote or changed, with the most recent edits in full.
4. Errors and Fixes: Every error, failed command, or test/build failure encountered, the root cause, and exactly how it was fixed. Note any fix that came from user feedback verbatim.
5. Problem Solving: Problems already solved and any in-progress diagnosis or troubleshooting, including hypotheses still being evaluated.
6. All User Messages: List ALL messages from the user that are not tool results, in order. Do NOT include this summarization instruction itself.
7. Pending Tasks: Tasks the user has explicitly asked for that are not yet complete. Do not invent tasks the user never requested.
8. Current Work: Precisely what you were doing immediately before this summary request, with the most recent file names, code, commands, and state. Be specific enough that work can resume mid-stream.
9. Optional Next Step: The single next step that directly continues the most recent work. If the prior task was finished, confirm with the user before starting anything new.

IMPORTANT: Do NOT call or use any tools. Respond with ONLY the <summary>...</summary> block as your text output, and nothing after the closing </summary> tag.`

// buildGenericCompactRequestBody converts an incoming OpenAI /responses/compact
// request body into a normal Responses/chat turn that asks an ordinary model
// to summarize. Unlike the Grok path it does not require the upstream to return
// reasoning.encrypted_content; the visible summary text is what sub2api keeps.
func buildGenericCompactRequestBody(body []byte) ([]byte, error) {
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, fmt.Errorf("decode compact request: %w", err)
	}

	input, err := normalizeGenericCompactInput(payload["input"])
	if err != nil {
		return nil, err
	}
	// Drop V2 compaction_trigger control items: they are request-side signals for
	// native OpenAI streaming compaction, not real conversation content. An ordinary
	// upstream model cannot act on them, so the emulated turn asks for a summary
	// explicitly via the appended prompt.
	filtered := make([]any, 0, len(input))
	for _, raw := range input {
		if item, ok := raw.(map[string]any); ok {
			if strings.TrimSpace(stringValue(item["type"])) == "compaction_trigger" {
				continue
			}
		}
		filtered = append(filtered, raw)
	}
	input = filtered
	input = append(input, map[string]any{
		"type": "message",
		"role": "user",
		"content": []any{map[string]any{
			"type": "input_text",
			"text": genericCompactSummaryPrompt,
		}},
	})
	payload["input"] = input
	// A summarization turn must not persist server-side nor attach tools.
	payload["store"] = false
	payload["stream"] = false
	delete(payload, "previous_response_id")
	delete(payload, "include")
	if tools, ok := payload["tools"].([]any); ok && len(tools) > 0 {
		payload["tool_choice"] = "none"
	}

	encoded, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("encode compact request: %w", err)
	}
	return encoded, nil
}

func normalizeGenericCompactInput(value any) ([]any, error) {
	switch input := value.(type) {
	case nil:
		return []any{}, nil
	case []any:
		return input, nil
	case string:
		return []any{map[string]any{
			"type": "message",
			"role": "user",
			"content": []any{map[string]any{
				"type": "input_text",
				"text": input,
			}},
		}}, nil
	case map[string]any:
		return []any{input}, nil
	default:
		return nil, fmt.Errorf("compact input must be a string, object, or array")
	}
}

// convertGenericResponseToOpenAICompact maps an ordinary upstream Responses turn
// (no reasoning required) back onto the OpenAI compaction wire shape. The
// visible summary text is encoded into encrypted_content with sub2api's own
// self-consistent scheme so the gateway can restore it on a later turn.
func convertGenericResponseToOpenAICompact(body []byte) ([]byte, error) {
	var response map[string]any
	if err := json.Unmarshal(body, &response); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}

	summary := strings.TrimSpace(extractGenericResponseSummary(response))
	if summary == "" {
		return nil, fmt.Errorf("generic compact response has no summary text")
	}

	compactItem := map[string]any{
		"id":                "cmp_" + strings.ReplaceAll(uuid.NewString(), "-", ""),
		"type":              "compaction",
		"status":            "completed",
		"encrypted_content": encodeGenericCompactionContent(summary),
		"summary": []any{map[string]any{
			"type": "summary_text",
			"text": summary,
		}},
	}
	response["output"] = []any{compactItem}
	response["status"] = "completed"
	delete(response, "output_text")

	encoded, err := json.Marshal(response)
	if err != nil {
		return nil, fmt.Errorf("encode compact response: %w", err)
	}
	return encoded, nil
}

// extractGenericResponseSummary pulls the assistant's summary text from an
// ordinary Responses body, preferring the output message content and falling
// back to output_text.
func extractGenericResponseSummary(response map[string]any) string {
	if output, ok := response["output"].([]any); ok {
		var parts []string
		for _, raw := range output {
			item, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			if strings.TrimSpace(stringValue(item["type"])) != "message" {
				continue
			}
			if content, ok := item["content"].([]any); ok {
				for _, rawContent := range content {
					part, ok := rawContent.(map[string]any)
					if !ok {
						continue
					}
					if text := strings.TrimSpace(stringValue(part["text"])); text != "" {
						parts = append(parts, text)
					}
				}
			}
		}
		if joined := strings.TrimSpace(strings.Join(parts, "\n")); joined != "" {
			return joined
		}
	}
	return strings.TrimSpace(stringValue(response["output_text"]))
}

// convertOpenAICompactInputsForGeneric expands prior compaction items into
// readable conversation context for an ordinary upstream. Self-produced
// compaction blobs (our s2a1: marker) are decoded back to their summary text.
// Upstream-native opaque blobs are preserved verbatim; the summary field that
// accompanied them is folded in as plain text when present, so the visible
// context is never silently dropped.
func convertOpenAICompactInputsForGeneric(body []byte) ([]byte, error) {
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, err
	}
	items, ok := payload["input"].([]any)
	if !ok {
		return body, nil
	}

	changed := false
	converted := make([]any, 0, len(items))
	for _, raw := range items {
		item, ok := raw.(map[string]any)
		if !ok || !isOpenAICompactionType(stringValue(item["type"])) {
			converted = append(converted, raw)
			continue
		}
		encrypted := strings.TrimSpace(stringValue(item["encrypted_content"]))
		summaryText := compactSummaryText(item["summary"])
		if isSelfProducedCompactionEnc(encrypted) {
			// Prefer the encoded payload (self-consistent) unless the summary
			// field already carries an equivalent readable copy.
			decoded, ok := decodeGenericCompactionContent(encrypted)
			if ok && summaryText == "" {
				summaryText = decoded
			}
			changed = true
			pushed := false
			if summaryText != "" {
				converted = append(converted, genericCompactSummaryMessage(summaryText))
				pushed = true
			}
			if !pushed {
				// Keep the compaction item if we could not produce text at all;
				// avoids silently shrinking history.
				converted = append(converted, raw)
			}
			continue
		}
		// Upstream-native blob: keep it intact but carry forward any visible
		// summary so the model does not lose that context.
		if summaryText != "" {
			changed = true
			converted = append(converted, raw, genericCompactSummaryMessage(summaryText))
			continue
		}
		converted = append(converted, raw)
	}
	if !changed {
		return body, nil
	}
	payload["input"] = converted
	encoded, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	return encoded, nil
}

func genericCompactSummaryMessage(summary string) map[string]any {
	return map[string]any{
		"type": "message",
		"role": "user",
		"content": []any{map[string]any{
			"type": "input_text",
			"text": "<conversation_summary>\n" + summary + "\n</conversation_summary>",
		}},
	}
}

func encodeGenericCompactionContent(summary string) string {
	return genericCompactEncodedPrefix + base64.StdEncoding.EncodeToString([]byte(summary))
}

func decodeGenericCompactionContent(encrypted string) (string, bool) {
	if !isSelfProducedCompactionEnc(encrypted) {
		return "", false
	}
	decoded, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(encrypted, genericCompactEncodedPrefix))
	if err != nil {
		return "", false
	}
	return string(decoded), true
}

func isSelfProducedCompactionEnc(encrypted string) bool {
	return strings.HasPrefix(encrypted, genericCompactEncodedPrefix)
}
