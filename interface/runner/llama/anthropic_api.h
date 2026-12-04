/**
 * Anthropic Messages API support for gguf_server (POST /v1/messages), so
 * Claude Code and other Anthropic-API clients can drive a local model.
 *
 * The prompt is rendered in the Qwen3.5 / Qwen3-Coder chat format (ChatML,
 * <think> reasoning, tools listed in the system turn, XML tool calls):
 *
 *   <tool_call>
 *   <function=NAME>
 *   <parameter=KEY>
 *   VALUE
 *   </parameter>
 *   </function>
 *   </tool_call>
 *
 * Model output is split back into thinking / text / tool_use content blocks,
 * either at the end (parseOutput) or incrementally while streaming
 * (OutputStreamer).
 */
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace anthropic {

using ojson = nlohmann::ordered_json;

struct ToolCall {
  std::string id;
  std::string name;
  ojson input = ojson::object();
};

/// Assistant output split into its parts.
struct ParsedOutput {
  std::string thinking;
  std::string text;
  std::vector<ToolCall> toolCalls;
};

/// Raw text of assistant turns this server generated, keyed by
/// assistantKey(). Rendering a returned turn verbatim keeps the prompt a
/// byte-exact extension of what the model already processed, so the server
/// can reuse its KV / recurrent state instead of prefilling from scratch.
class RawTurnCache {
public:
  void put(const std::string &key, const std::string &raw);
  const std::string *find(const std::string &key) const;

  /// Records tool calls as this server generated them, by tool_use id. The
  /// client may echo a normalized input back (Claude Code drops a leading
  /// "cd <cwd> &&" from Bash commands), so repeat detection compares these.
  void putCalls(const std::vector<ToolCall> &calls);
  const std::string *findCall(const std::string &id) const;

private:
  static constexpr size_t kMaxEntries = 1024;
  std::map<std::string, std::string> entries_;
  std::vector<std::string> order_;
};

/// Key for an assistant turn: its first tool_use id, else its text.
std::string assistantKey(const ojson &contentBlocks);
std::string assistantKey(const ParsedOutput &out);

/// Renders a Messages API request body (system, messages, tools) to the
/// prompt string, ending with the assistant generation prompt. thinking
/// selects whether the model reasons first ("<think>\n") or skips it.
std::string
renderPrompt(const ojson &body, bool thinking, const RawTurnCache &rawTurns);

/// The generation prompt appended after the last message, which is also the
/// start of the assistant turn as rendered back into later prompts.
std::string generationPrefix(bool thinking);

/// Splits complete model output (text generated after renderPrompt's
/// generation prompt) into thinking, text and tool calls. Parameter values
/// are typed by the matching tool's input_schema. Tool calls get fresh ids.
ParsedOutput
parseOutput(const std::string &generated, bool thinking, const ojson &tools);

/// True when @p calls (non-empty) are the same tools with the same inputs as
/// those of each of the last @p turns assistant turns in the request: the
/// model is stuck repeating one action. Earlier calls are taken from
/// @p generated when it knows their ids, else from the request's echo.
bool repeatsRecentToolCalls(const ojson &body,
                            const std::vector<ToolCall> &calls,
                            int turns,
                            const RawTurnCache *generated = nullptr);

/// Incremental splitter for streaming. feed() takes the full text generated
/// so far and reports newly final thinking / text through the callbacks;
/// anything that may still be the start of a tag is held back. Tool calls are
/// only parsed by finish().
class OutputStreamer {
public:
  using Emit = std::function<void(const std::string &)>;
  OutputStreamer(bool thinking, Emit onThinking, Emit onText);
  void feed(const std::string &full);
  /// Flushes held-back text and returns the complete parse of @p full.
  ParsedOutput finish(const std::string &full, const ojson &tools);

private:
  enum class State { Thinking, Text, Tools };
  void advance(const std::string &full, bool final);
  State state_;
  size_t pos_ = 0;
  size_t toolsStart_ = 0;
  bool thinkStarted_ = false;
  bool textStarted_ = false;
  Emit onThinking_, onText_;
};

} // namespace anthropic
