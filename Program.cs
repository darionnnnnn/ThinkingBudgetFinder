// ThinkingBudgetFinder
//
// 目的：對地端 OpenAI 相容 API（/v1/chat/completions）重複送出同一組 prompt，
// 用「指數成長 + 二分逼近」找出讓推理模型的 <think> 思考階段能穩定在 finish_reason=="stop"
// 結束、而不是被 max_tokens 硬切斷（也就是避免思考模式無窮迴圈燒光 token）的最小安全 max_tokens，
// 再套用安全係數給出建議值。
//
// 使用方式：
//   1. 把下面 Config 區塊的 BaseUrl / Model / PromptSample 換成你自己的。
//   2. dotnet run
//
// 判斷「這次思考有正常結束」的邏輯（IsSafe）：
//   - finish_reason == "stop"（不是被 max_tokens 切斷的 "length"）
//   - 而且如果 content 裡有 <think> 標籤，必須同時看到對應的 </think>（沒有被腰斬）
//   - 且沒有逾時 / 沒有例外

using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

// ========================= Config：改這裡 =========================

// 地端 API 的 chat/completions 端點（OpenAI 相容格式）
const string BaseUrl = "http://localhost:8000/v1/chat/completions";

// 若地端 API 需要 API Key 才留，不需要就留空字串
const string ApiKey = "";

// 模型名稱（依你地端 server 設定填）
const string Model = "your-model-name";

// 你要拿來測試的 prompt sample —— 留給你自己填
string PromptSample = "";

// 可選：system prompt，不需要就留空字串
const string SystemPrompt = "";

// 取樣參數：思考型模型通常不建議 temperature=0，維持你平常會用的設定即可
const double Temperature = 0.6;

// 每個候選 max_tokens 值要重複測幾次（生成有隨機性，多測幾次才知道穩不穩）
const int TrialsPerCandidate = 3;

// 指數成長搜尋的起點 / 上限（超過上限還在被切斷，就直接回報「疑似無窮迴圈」）
const int MinCandidate = 256;
const int MaxCandidateCap = 32768;

// 二分逼近時的最小分辨率（小於這個差距就停止逼近）
const int RefineStep = 128;

// 最終建議值 = 觀察到的安全門檻 * 安全係數，再無條件進位到 RecommendRoundTo 的倍數
const double SafetyMultiplier = 1.3;
const int RecommendRoundTo = 256;

// 單次 API 呼叫的逾時秒數（避免真的卡住的請求讓程式永遠掛著）
const int PerRequestTimeoutSeconds = 300;

// ===================================================================

if (string.IsNullOrWhiteSpace(PromptSample))
{
    Console.WriteLine("請先在 Program.cs 頂端把 PromptSample 填成你要測試的 prompt，再重新執行。");
    return;
}

using var http = new HttpClient();
if (!string.IsNullOrWhiteSpace(ApiKey))
{
    http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", ApiKey);
}

Console.WriteLine($"BaseUrl        : {BaseUrl}");
Console.WriteLine($"Model          : {Model}");
Console.WriteLine($"TrialsPerCand. : {TrialsPerCandidate}");
Console.WriteLine($"搜尋範圍       : {MinCandidate} ~ {MaxCandidateCap}");
Console.WriteLine(new string('-', 70));

var candidates = GenerateExponentialCandidates(MinCandidate, MaxCandidateCap);

int lastUnsafeCandidate = 0;
CandidateResult? firstSafe = null;

foreach (var candidate in candidates)
{
    var result = await TestCandidateAsync(candidate);
    PrintCandidateSummary(result);

    if (result.AllSafe)
    {
        firstSafe = result;
        break;
    }

    lastUnsafeCandidate = candidate;
}

if (firstSafe == null)
{
    Console.WriteLine();
    Console.WriteLine(new string('=', 70));
    Console.WriteLine($"警告：一路測到上限 {MaxCandidateCap} tokens，思考階段仍然沒有穩定在 finish_reason==stop 結束。");
    Console.WriteLine("這通常不是「max_tokens 不夠大」，而是模型/取樣參數本身有無窮迴圈傾向（例如 temperature、");
    Console.WriteLine("repetition penalty、或缺少正確的 stop token）。建議先檢查這些設定，而不是繼續加大 max_tokens。");
    Console.WriteLine(new string('=', 70));
    return;
}

// 二分逼近：在「最後一個不安全」與「第一個安全」之間找更精確的門檻
int lo = lastUnsafeCandidate;
int hi = firstSafe.Candidate;
CandidateResult best = firstSafe;

Console.WriteLine();
Console.WriteLine($"開始二分逼近，範圍 [{lo}, {hi}] ...");

while (hi - lo > RefineStep)
{
    int mid = RoundToStep((lo + hi) / 2, 32);
    if (mid <= lo || mid >= hi) break;

    var midResult = await TestCandidateAsync(mid);
    PrintCandidateSummary(midResult);

    if (midResult.AllSafe)
    {
        hi = mid;
        best = midResult;
    }
    else
    {
        lo = mid;
    }
}

int recommended = Math.Min(MaxCandidateCap, RoundUp((int)Math.Ceiling(hi * SafetyMultiplier), RecommendRoundTo));

Console.WriteLine();
Console.WriteLine(new string('=', 70));
Console.WriteLine("結果");
Console.WriteLine(new string('=', 70));
Console.WriteLine($"觀察到的最小安全門檻（未加安全係數）: {hi} tokens");
Console.WriteLine($"該門檻下實際觀察到的最大 completion_tokens: {best.MaxObservedCompletionTokens?.ToString() ?? "N/A"}");
Console.WriteLine($"建議 max_tokens 設定值（含 x{SafetyMultiplier} 安全係數）: {recommended}");
Console.WriteLine(new string('=', 70));

// ========================= 以下是實作細節 =========================

static List<int> GenerateExponentialCandidates(int min, int max)
{
    var list = new List<int>();
    int v = min;
    while (v <= max)
    {
        list.Add(v);
        v *= 2;
    }
    if (list.Count == 0 || list[^1] < max) list.Add(max);
    return list;
}

static int RoundToStep(int value, int step)
{
    return (int)Math.Round(value / (double)step) * step;
}

static int RoundUp(int value, int step)
{
    return (int)Math.Ceiling(value / (double)step) * step;
}

void PrintCandidateSummary(CandidateResult result)
{
    Console.WriteLine();
    Console.WriteLine($"[max_tokens={result.Candidate}] -> {(result.AllSafe ? "安全（全部 trial 都正常結束）" : "不安全（至少一個 trial 被切斷/逾時/例外）")}");
    foreach (var t in result.Trials)
    {
        string status = t.ErrorMessage != null ? $"ERROR({t.ErrorMessage})"
            : t.TimedOut ? "TIMEOUT"
            : t.FinishReason ?? "unknown";

        Console.WriteLine(
            $"  trial {t.TrialIndex}/{TrialsPerCandidate}: finish={status,-10} " +
            $"completion_tokens={(t.CompletionTokens?.ToString() ?? "N/A"),-6} " +
            $"thinking_closed={t.ThinkingClosed,-5} elapsed={t.ElapsedMs}ms");
    }
}

async Task<CandidateResult> TestCandidateAsync(int candidateMaxTokens)
{
    var trials = new List<TrialResult>();
    for (int i = 1; i <= TrialsPerCandidate; i++)
    {
        trials.Add(await RunSingleTrialAsync(candidateMaxTokens, i));
    }

    bool allSafe = trials.All(IsSafe);
    int? maxObserved = trials.Where(IsSafe).Select(t => t.CompletionTokens).Where(v => v.HasValue).Select(v => v!.Value).DefaultIfEmpty().Max();
    if (maxObserved == 0 && !trials.Any(t => IsSafe(t) && t.CompletionTokens.HasValue)) maxObserved = null;

    return new CandidateResult(candidateMaxTokens, trials, allSafe, maxObserved);
}

static bool IsSafe(TrialResult t)
{
    return t.ErrorMessage == null && !t.TimedOut && t.FinishReason == "stop" && t.ThinkingClosed;
}

async Task<TrialResult> RunSingleTrialAsync(int candidateMaxTokens, int trialIndex)
{
    var messages = new JsonArray();
    if (!string.IsNullOrWhiteSpace(SystemPrompt))
    {
        messages.Add(new JsonObject { ["role"] = "system", ["content"] = SystemPrompt });
    }
    messages.Add(new JsonObject { ["role"] = "user", ["content"] = PromptSample });

    var requestBody = new JsonObject
    {
        ["model"] = Model,
        ["messages"] = messages,
        ["max_tokens"] = candidateMaxTokens,
        ["temperature"] = Temperature,
        ["stream"] = false
    };

    using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(PerRequestTimeoutSeconds));
    var sw = System.Diagnostics.Stopwatch.StartNew();

    try
    {
        using var content = new StringContent(requestBody.ToJsonString(), Encoding.UTF8, "application/json");
        using var response = await http.PostAsync(BaseUrl, content, cts.Token);
        var responseText = await response.Content.ReadAsStringAsync(cts.Token);
        sw.Stop();

        if (!response.IsSuccessStatusCode)
        {
            return new TrialResult(trialIndex, sw.ElapsedMilliseconds, null, null, false, false, $"HTTP {(int)response.StatusCode}: {Truncate(responseText, 200)}");
        }

        using var doc = JsonDocument.Parse(responseText);
        var root = doc.RootElement;
        var choice = root.GetProperty("choices")[0];

        string? finishReason = choice.TryGetProperty("finish_reason", out var fr) ? fr.GetString() : null;

        var message = choice.GetProperty("message");
        string messageContent = message.TryGetProperty("content", out var c) && c.ValueKind == JsonValueKind.String ? c.GetString() ?? "" : "";
        string? reasoningContent = message.TryGetProperty("reasoning_content", out var rc) && rc.ValueKind == JsonValueKind.String ? rc.GetString() : null;

        int? completionTokens = null;
        if (root.TryGetProperty("usage", out var usage) && usage.TryGetProperty("completion_tokens", out var ct))
        {
            completionTokens = ct.GetInt32();
        }

        bool thinkingClosed = DetermineThinkingClosed(messageContent, reasoningContent, finishReason);

        return new TrialResult(trialIndex, sw.ElapsedMilliseconds, finishReason, completionTokens, thinkingClosed, false, null);
    }
    catch (OperationCanceledException)
    {
        sw.Stop();
        return new TrialResult(trialIndex, sw.ElapsedMilliseconds, null, null, false, true, null);
    }
    catch (Exception ex)
    {
        sw.Stop();
        return new TrialResult(trialIndex, sw.ElapsedMilliseconds, null, null, false, false, ex.Message);
    }
}

static bool DetermineThinkingClosed(string content, string? reasoningContent, string? finishReason)
{
    // 有些地端 server 會把思考內容拆到獨立的 reasoning_content 欄位，
    // 這種情況下只要 finish_reason == stop 就代表思考已經正常結束並接著吐出正式回答。
    if (reasoningContent != null)
    {
        return finishReason == "stop";
    }

    bool hasOpenTag = content.Contains("<think>", StringComparison.OrdinalIgnoreCase);
    bool hasCloseTag = content.Contains("</think>", StringComparison.OrdinalIgnoreCase);

    if (hasOpenTag)
    {
        // 有開標籤就一定要有對應的閉標籤，否則代表思考被 max_tokens 腰斬
        return hasCloseTag;
    }

    // content 裡完全沒有 <think> 標籤：可能模型沒有輸出可見思考，
    // 這種情況只能單純依賴 finish_reason 判斷是否正常結束
    return finishReason == "stop";
}

static string Truncate(string s, int max) => s.Length <= max ? s : s[..max] + "...";

record TrialResult(int TrialIndex, long ElapsedMs, string? FinishReason, int? CompletionTokens, bool ThinkingClosed, bool TimedOut, string? ErrorMessage);

record CandidateResult(int Candidate, List<TrialResult> Trials, bool AllSafe, int? MaxObservedCompletionTokens);
