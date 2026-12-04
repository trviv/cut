#include "anthropic_api.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <random>

namespace anthropic {

namespace {

const std::string kThinkEnd = "</think>";
const std::string kToolCall = "<tool_call>";
const std::string kFunction = "<function=";

const std::string kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format "
    "with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
    "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
    "specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters "
    "MUST be specified\n- You may provide optional reasoning for your "
    "function call in natural language BEFORE the function call, but NOT "
    "after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about "
    "function calls\n</IMPORTANT>";

bool isSpace(char c) {
  return c == ' ' || c == '\n' || c == '\t' || c == '\r';
}

std::string trim(const std::string &s) {
  size_t b = 0, e = s.size();
  while (b < e && isSpace(s[b]))
    ++b;
  while (e > b && isSpace(s[e - 1]))
    --e;
  return s.substr(b, e - b);
}

/// Length of the longest suffix of s[from, end) that is a proper prefix of
/// tag (text that may still turn into the tag).
size_t partialTagSuffix(const std::string &s,
                        size_t from,
                        size_t end,
                        const std::string &tag) {
  const size_t avail = end - from;
  for (size_t len = std::min(avail, tag.size() - 1); len > 0; --len) {
    if (s.compare(end - len, len, tag, 0, len) == 0)
      return len;
  }
  return 0;
}

std::string newToolId() {
  static std::mutex mu;
  static std::mt19937_64 rng{std::random_device{}()};
  std::lock_guard<std::mutex> lock(mu);
  static const char *hex = "0123456789abcdef";
  std::string id = "toolu_cut_";
  for (int i = 0; i < 20; ++i)
    id += hex[rng() & 15u];
  return id;
}

/// Text of a content value: a string, or the text parts of a block list.
std::string contentText(const ojson &content) {
  if (content.is_string())
    return content.get<std::string>();
  std::string out;
  if (!content.is_array())
    return out;
  for (const auto &part : content) {
    const std::string type = part.value("type", "");
    std::string piece;
    if (type == "text") {
      piece = part.value("text", "");
    } else if (type == "image" || type == "document") {
      piece = "[" + type + " omitted: not supported by this server]";
    }
    if (piece.empty())
      continue;
    if (!out.empty())
      out += "\n";
    out += piece;
  }
  return out;
}

/// input_schema type of one parameter ("" when unknown or ambiguous).
std::string paramType(const ojson &tools,
                      const std::string &toolName,
                      const std::string &param) {
  if (!tools.is_array())
    return "";
  for (const auto &t : tools) {
    if (t.value("name", "") != toolName)
      continue;
    const auto sch = t.find("input_schema");
    if (sch == t.end() || !sch->contains("properties"))
      return "";
    const auto &props = (*sch)["properties"];
    const auto p = props.find(param);
    if (p == props.end() || !p->is_object())
      return "";
    const auto ty = p->find("type");
    if (ty == p->end())
      return "";
    if (ty->is_string())
      return ty->get<std::string>();
    return "";
  }
  return "";
}

/// Converts one raw parameter value to JSON, typed by the schema.
ojson typedValue(const std::string &raw, const std::string &type) {
  if (type == "string")
    return raw;
  const std::string t = trim(raw);
  const bool looksStructured =
      !t.empty() && (t.front() == '{' || t.front() == '[');
  if (!type.empty() || looksStructured) {
    try {
      return ojson::parse(t);
    } catch (const std::exception &) {}
  }
  return raw;
}

/// Parses the tool-call section of an output (from the first <tool_call> or
/// <function= on). Accepts the XML form and, as a fallback, the older JSON
/// form <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
std::vector<ToolCall> parseToolCalls(const std::string &s, const ojson &tools) {
  std::vector<ToolCall> calls;
  size_t at = s.find(kFunction);
  while (at != std::string::npos) {
    const size_t nameStart = at + kFunction.size();
    const size_t nameEnd = s.find('>', nameStart);
    if (nameEnd == std::string::npos)
      break;
    ToolCall call;
    call.id = newToolId();
    call.name = trim(s.substr(nameStart, nameEnd - nameStart));
    size_t bodyEnd = s.find("</function>", nameEnd);
    const size_t nextFn = s.find(kFunction, nameEnd);
    if (bodyEnd == std::string::npos ||
        (nextFn != std::string::npos && nextFn < bodyEnd))
      bodyEnd = nextFn == std::string::npos ? s.size() : nextFn;
    const std::string body = s.substr(nameEnd + 1, bodyEnd - nameEnd - 1);

    const std::string kParam = "<parameter=";
    size_t p = body.find(kParam);
    while (p != std::string::npos) {
      const size_t keyStart = p + kParam.size();
      const size_t keyEnd = body.find('>', keyStart);
      if (keyEnd == std::string::npos)
        break;
      const std::string key = trim(body.substr(keyStart, keyEnd - keyStart));
      size_t valEnd = body.find("</parameter>", keyEnd);
      const size_t nextParam = body.find(kParam, keyEnd);
      if (valEnd == std::string::npos ||
          (nextParam != std::string::npos && nextParam < valEnd))
        valEnd = nextParam == std::string::npos ? body.size() : nextParam;
      std::string value = body.substr(keyEnd + 1, valEnd - keyEnd - 1);
      // The format puts the value on its own lines: drop one newline each side.
      if (!value.empty() && value.front() == '\n')
        value.erase(0, 1);
      if (!value.empty() && value.back() == '\n')
        value.pop_back();
      call.input[key] = typedValue(value, paramType(tools, call.name, key));
      p = body.find(kParam, valEnd);
    }
    calls.push_back(std::move(call));
    at = s.find(kFunction, bodyEnd);
  }
  if (!calls.empty())
    return calls;

  // JSON fallback.
  size_t tc = s.find(kToolCall);
  while (tc != std::string::npos) {
    const size_t start = tc + kToolCall.size();
    size_t end = s.find("</tool_call>", start);
    if (end == std::string::npos)
      end = s.size();
    try {
      const ojson j = ojson::parse(trim(s.substr(start, end - start)));
      if (j.contains("name")) {
        ToolCall call;
        call.id = newToolId();
        call.name = j["name"].get<std::string>();
        if (j.contains("arguments")) {
          call.input = j["arguments"].is_string()
                           ? ojson::parse(j["arguments"].get<std::string>())
                           : j["arguments"];
        }
        calls.push_back(std::move(call));
      }
    } catch (const std::exception &) {}
    tc = s.find(kToolCall, end);
  }
  return calls;
}

/// One flattened chat message in template terms.
struct Item {
  std::string role; // user | assistant | tool | system
  std::string content;
  std::string reasoning;
  std::vector<ToolCall> calls;
  const std::string *raw = nullptr; // verbatim assistant turn, if known
};

std::string renderToolCalls(const std::vector<ToolCall> &calls,
                            bool afterContent) {
  std::string out;
  for (size_t i = 0; i < calls.size(); ++i) {
    if (i == 0)
      out += afterContent ? "\n\n<tool_call>\n<function="
                          : "<tool_call>\n<function=";
    else
      out += "\n<tool_call>\n<function=";
    out += calls[i].name + ">\n";
    for (const auto &[key, value] : calls[i].input.items()) {
      out += "<parameter=" + key + ">\n";
      out += value.is_string() ? value.get<std::string>() : value.dump();
      out += "\n</parameter>\n";
    }
    out += "</function>\n</tool_call>";
  }
  return out;
}

} // namespace

void RawTurnCache::put(const std::string &key, const std::string &raw) {
  if (key.empty())
    return;
  if (entries_.find(key) == entries_.end()) {
    order_.push_back(key);
    if (order_.size() > kMaxEntries) {
      entries_.erase(order_.front());
      order_.erase(order_.begin());
    }
  }
  entries_[key] = raw;
}

const std::string *RawTurnCache::find(const std::string &key) const {
  const auto it = entries_.find(key);
  return it == entries_.end() ? nullptr : &it->second;
}

std::string assistantKey(const ojson &content) {
  if (content.is_string())
    return "text:" + trim(content.get<std::string>());
  std::string text;
  if (content.is_array()) {
    for (const auto &b : content) {
      const std::string type = b.value("type", "");
      if (type == "tool_use")
        return "tool:" + b.value("id", "");
      if (type == "text")
        text += b.value("text", "");
    }
  }
  return "text:" + trim(text);
}

std::string assistantKey(const ParsedOutput &out) {
  if (!out.toolCalls.empty())
    return "tool:" + out.toolCalls.front().id;
  return "text:" + trim(out.text);
}

std::string generationPrefix(bool thinking) {
  return thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
}

std::string
renderPrompt(const ojson &body, bool thinking, const RawTurnCache &rawTurns) {
  // System prompt: a string or a list of text blocks. Claude Code's billing
  // header block carries nothing for the model.
  std::string system;
  if (body.contains("system")) {
    const auto &sys = body["system"];
    if (sys.is_string()) {
      system = sys.get<std::string>();
    } else if (sys.is_array()) {
      for (const auto &b : sys) {
        const std::string text = b.value("text", "");
        if (text.rfind("x-anthropic-billing-header", 0) == 0)
          continue;
        if (!system.empty())
          system += "\n";
        system += text;
      }
    }
  }
  // Claude Code also sends role "system" messages (environment, skills).
  // Those ahead of the first assistant turn join the system prompt, which
  // stays fixed across the conversation; later ones render as system turns
  // in place (the chat template allows system only first, but a mid-chat
  // system turn reads better than passing it off as the user).
  const ojson messages = body.value("messages", ojson::array());
  for (const auto &msg : messages) {
    const std::string role = msg.value("role", "user");
    if (role == "assistant")
      break;
    if (role != "system")
      continue;
    const std::string text =
        trim(contentText(msg.contains("content") ? msg["content"] : ojson("")));
    if (text.empty())
      continue;
    if (!system.empty())
      system += "\n\n";
    system += text;
  }
  system = trim(system);

  std::string out;
  bool haveTools = false;
  if (body.contains("tools") && body["tools"].is_array()) {
    std::string list;
    for (const auto &t : body["tools"]) {
      if (!t.contains("name") || !t.contains("input_schema"))
        continue; // server-side tools (web search etc.) cannot run here
      ojson fn = {{"type", "function"},
                  {"function",
                   {{"name", t["name"]},
                    {"description", t.value("description", "")},
                    {"parameters", t["input_schema"]}}}};
      list += "\n" + fn.dump();
    }
    if (!list.empty()) {
      haveTools = true;
      out += "<|im_start|>system\n# Tools\n\nYou have access to the following "
             "functions:\n\n<tools>" +
             list + "\n</tools>" + kToolInstructions;
      if (!system.empty())
        out += "\n\n" + system;
      out += "<|im_end|>\n";
    }
  }
  if (!haveTools && !system.empty())
    out += "<|im_start|>system\n" + system + "<|im_end|>\n";

  // Flatten the Messages API turns: a user message's tool_result blocks
  // become tool messages, its other blocks a user message.
  std::vector<Item> items;
  bool seenAssistant = false;
  for (const auto &msg : messages) {
    const std::string role = msg.value("role", "user");
    const ojson content = msg.contains("content") ? msg["content"] : ojson("");
    if (role == "system") {
      if (seenAssistant)
        items.push_back({"system", contentText(content)});
      continue; // otherwise already part of the system prompt
    }
    if (role == "assistant") {
      seenAssistant = true;
      Item it;
      it.role = "assistant";
      it.raw = rawTurns.find(assistantKey(content));
      if (content.is_string()) {
        it.content = content.get<std::string>();
      } else if (content.is_array()) {
        for (const auto &b : content) {
          const std::string type = b.value("type", "");
          if (type == "thinking") {
            it.reasoning += b.value("thinking", "");
          } else if (type == "text") {
            it.content += b.value("text", "");
          } else if (type == "tool_use") {
            ToolCall call;
            call.id = b.value("id", "");
            call.name = b.value("name", "");
            if (b.contains("input") && b["input"].is_object())
              call.input = b["input"];
            it.calls.push_back(std::move(call));
          }
        }
      }
      items.push_back(std::move(it));
      continue;
    }
    if (content.is_string()) {
      items.push_back({"user", content.get<std::string>()});
      continue;
    }
    std::string pending;
    auto flushUser = [&] {
      if (!pending.empty())
        items.push_back({"user", pending});
      pending.clear();
    };
    for (const auto &b : content) {
      const std::string type = b.value("type", "");
      if (type == "tool_result") {
        flushUser();
        std::string text =
            b.contains("content") ? contentText(b["content"]) : std::string();
        if (b.value("is_error", false) &&
            text.find("error") == std::string::npos)
          text = "Error: " + text;
        items.push_back({"tool", text});
      } else {
        const std::string text = contentText(ojson::array({b}));
        if (text.empty())
          continue;
        if (!pending.empty())
          pending += "\n";
        pending += text;
      }
    }
    flushUser();
  }

  for (size_t i = 0; i < items.size(); ++i) {
    const Item &it = items[i];
    if (it.role == "user" || it.role == "system") {
      out +=
          "<|im_start|>" + it.role + "\n" + trim(it.content) + "<|im_end|>\n";
    } else if (it.role == "assistant") {
      out += "<|im_start|>assistant\n";
      if (it.raw) {
        out += *it.raw;
      } else {
        const std::string content = trim(it.content);
        out += "<think>\n" + trim(it.reasoning) + "\n</think>\n\n" + content;
        out += renderToolCalls(it.calls, !content.empty());
      }
      out += "<|im_end|>\n";
    } else { // tool
      if (i == 0 || items[i - 1].role != "tool")
        out += "<|im_start|>user";
      out += "\n<tool_response>\n" + trim(it.content) + "\n</tool_response>";
      if (i + 1 == items.size() || items[i + 1].role != "tool")
        out += "<|im_end|>\n";
    }
  }
  out += "<|im_start|>assistant\n" + generationPrefix(thinking);
  return out;
}

namespace {

/// Comparable form of one tool call: sorted keys (nlohmann::json), trimmed
/// strings, and a Bash command without a leading "cd <dir> &&", which
/// Claude Code strips before echoing the call back.
std::string canonicalCall(const std::string &name, const ojson &input) {
  nlohmann::json in = nlohmann::json::parse(input.dump());
  if (in.is_object()) {
    for (auto &[k, v] : in.items())
      if (v.is_string())
        v = trim(v.get<std::string>());
    if (name == "Bash" && in.contains("command") && in["command"].is_string()) {
      std::string cmd = in["command"].get<std::string>();
      if (cmd.rfind("cd ", 0) == 0) {
        const size_t amp = cmd.find("&&");
        if (amp != std::string::npos &&
            cmd.find_first_of(";|\n", 0) > amp) // a plain "cd X && ..." only
          cmd = trim(cmd.substr(amp + 2));
      }
      in["command"] = cmd;
    }
  }
  return nlohmann::json{{"name", name}, {"input", in}}.dump();
}

} // namespace

void RawTurnCache::putCalls(const std::vector<ToolCall> &calls) {
  for (const auto &c : calls)
    put("call:" + c.id, canonicalCall(c.name, c.input));
}

const std::string *RawTurnCache::findCall(const std::string &id) const {
  return find("call:" + id);
}

bool repeatsRecentToolCalls(const ojson &body,
                            const std::vector<ToolCall> &calls,
                            int turns,
                            const RawTurnCache *generated) {
  if (calls.empty() || turns <= 0 || !body.contains("messages"))
    return false;
  std::vector<std::string> mine;
  for (const auto &c : calls)
    mine.push_back(canonicalCall(c.name, c.input));
  int matched = 0;
  const auto &msgs = body["messages"];
  for (auto it = msgs.rbegin(); it != msgs.rend() && matched < turns; ++it) {
    if (it->value("role", "") != "assistant")
      continue;
    std::vector<std::string> theirs;
    if (it->contains("content") && (*it)["content"].is_array())
      for (const auto &b : (*it)["content"]) {
        if (b.value("type", "") != "tool_use")
          continue;
        const std::string *known =
            generated ? generated->findCall(b.value("id", "")) : nullptr;
        theirs.push_back(
            known ? *known
                  : canonicalCall(b.value("name", ""), b.contains("input")
                                                           ? b["input"]
                                                           : ojson::object()));
      }
    if (theirs != mine)
      return false;
    ++matched;
  }
  return matched == turns;
}

OutputStreamer::OutputStreamer(bool thinking, Emit onThinking, Emit onText)
    : state_(thinking ? State::Thinking : State::Text),
      onThinking_(std::move(onThinking)), onText_(std::move(onText)) {}

void OutputStreamer::feed(const std::string &full) {
  advance(full, false);
}

void OutputStreamer::advance(const std::string &full, bool final) {
  // Emits full[pos_, end) through emit, skipping leading whitespace until
  // the first visible character (started tracks that per block).
  auto emitSpan = [&](size_t end, bool &started, const Emit &emit) {
    size_t from = pos_;
    if (!started) {
      while (from < end && isSpace(full[from]))
        ++from;
      if (from < end)
        started = true;
    }
    if (from < end && emit)
      emit(full.substr(from, end - from));
    pos_ = end;
  };
  // Holds back trailing whitespace (it may turn out to precede a tag and be
  // trimmed) and any suffix that may still become one of the tags.
  auto safeEnd = [&](const std::vector<const std::string *> &tags) {
    size_t end = full.size();
    if (final) {
      while (end > pos_ && isSpace(full[end - 1]))
        --end;
      return end;
    }
    size_t hold = 0;
    for (const auto *tag : tags)
      hold = std::max(hold, partialTagSuffix(full, pos_, end, *tag));
    end -= hold;
    while (end > pos_ && isSpace(full[end - 1]))
      --end;
    return end;
  };

  while (true) {
    if (state_ == State::Thinking) {
      const size_t at = full.find(kThinkEnd, pos_);
      if (at == std::string::npos) {
        emitSpan(std::max(pos_, safeEnd({&kThinkEnd})), thinkStarted_,
                 onThinking_);
        return;
      }
      size_t end = at;
      while (end > pos_ && isSpace(full[end - 1]))
        --end;
      emitSpan(end, thinkStarted_, onThinking_);
      pos_ = at + kThinkEnd.size();
      state_ = State::Text;
      continue;
    }
    if (state_ == State::Text) {
      size_t at =
          std::min(full.find(kToolCall, pos_), full.find(kFunction, pos_));
      if (at == std::string::npos) {
        emitSpan(std::max(pos_, safeEnd({&kToolCall, &kFunction})),
                 textStarted_, onText_);
        return;
      }
      size_t end = at;
      while (end > pos_ && isSpace(full[end - 1]))
        --end;
      emitSpan(end, textStarted_, onText_);
      pos_ = at;
      toolsStart_ = at;
      state_ = State::Tools;
    }
    return; // Tools: parsed by finish()
  }
}

ParsedOutput OutputStreamer::finish(const std::string &full,
                                    const ojson &tools) {
  advance(full, true);
  ParsedOutput out;
  if (state_ == State::Tools)
    out.toolCalls = parseToolCalls(full.substr(toolsStart_), tools);
  return out;
}

ParsedOutput
parseOutput(const std::string &generated, bool thinking, const ojson &tools) {
  ParsedOutput out;
  OutputStreamer s(
      thinking, [&](const std::string &d) { out.thinking += d; },
      [&](const std::string &d) { out.text += d; });
  ParsedOutput tail = s.finish(generated, tools);
  out.toolCalls = std::move(tail.toolCalls);
  return out;
}

} // namespace anthropic
