// E-IO Studio —— E-IO 的桌面客户端（C++ / Dear ImGui / GLFW / OpenGL3）
// 它本身不训练模型：每个按钮都只是在后台运行旁边的 E-IO.exe（命令行版），
// 把输出实时显示在下面的日志里。所以客户端很小，真正干活的是 E-IO.exe。
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static const char* kVersion = "0.6.0";

// ---------------- 后台运行 E-IO.exe ----------------
struct Runner {
    std::mutex mu;
    std::string log;
    std::atomic<bool> busy{false};
    std::string current;

    void append(const std::string& s) {
        std::lock_guard<std::mutex> g(mu);
        log += s;
        if (log.size() > 400000) log.erase(0, log.size() - 300000);
    }
    void clear() { std::lock_guard<std::mutex> g(mu); log.clear(); }

    void run(const std::string& cmd, const std::string& label) {
        if (busy) { append("[Studio] 上一个任务还在跑，等它结束或点「停止」。\n"); return; }
        busy = true;
        current = label;
        append("\n$ " + cmd + "\n");
        std::thread([this, cmd]() { exec(cmd); busy = false; append("[Studio] 完成。\n"); }).detach();
    }

#ifdef _WIN32
    HANDLE proc = nullptr;
    static std::wstring wide(const std::string& s) {
        int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        std::wstring w(n, 0);
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
        if (!w.empty() && w.back() == 0) w.pop_back();
        return w;
    }
    void exec(const std::string& cmd) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE rd, wr;
        if (!CreatePipe(&rd, &wr, &sa, 0)) { append("[Studio] 建管道失败\n"); return; }
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOW si{}; si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES; si.hStdOutput = wr; si.hStdError = wr;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        PROCESS_INFORMATION pi{};
        std::wstring w = wide(cmd);
        if (!CreateProcessW(nullptr, &w[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            append("[Studio] 启动失败：找不到 E-IO.exe？把 E-IO-Studio.exe 和 E-IO.exe 放在同一个文件夹。\n");
            CloseHandle(rd); CloseHandle(wr); return;
        }
        proc = pi.hProcess;
        CloseHandle(wr);
        char buf[4096]; DWORD n;
        while (ReadFile(rd, buf, sizeof(buf), &n, nullptr) && n > 0) append(std::string(buf, n));
        WaitForSingleObject(pi.hProcess, INFINITE);
        CloseHandle(pi.hProcess); CloseHandle(pi.hThread); CloseHandle(rd);
        proc = nullptr;
    }
    void stop() { if (proc) { TerminateProcess(proc, 1); append("[Studio] 已停止。\n"); } }
#else
    FILE* pipe = nullptr;
    void exec(const std::string& cmd) {
        pipe = popen((cmd + " 2>&1").c_str(), "r");
        if (!pipe) { append("[Studio] 启动失败\n"); return; }
        char buf[4096]; size_t n;
        while ((n = fread(buf, 1, sizeof(buf), pipe)) > 0) append(std::string(buf, n));
        pclose(pipe); pipe = nullptr;
    }
    void stop() { append("[Studio] 这个系统上请直接关掉窗口来停止。\n"); }
#endif
};

static void set_env(const char* k, const std::string& v) {
#ifdef _WIN32
    SetEnvironmentVariableW(Runner::wide(k).c_str(), Runner::wide(v).c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}

static std::string exe_dir() {
#ifdef _WIN32
    wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH);
    int n = WideCharToMultiByte(CP_UTF8, 0, p, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n, 0); WideCharToMultiByte(CP_UTF8, 0, p, -1, &s[0], n, nullptr, nullptr);
    if (!s.empty() && s.back() == 0) s.pop_back();
    return s.substr(0, s.find_last_of("\\/"));
#else
    return ".";
#endif
}

static std::string q(const std::string& s) {  // 给参数加引号
    std::string o = "\"";
    for (char c : s) { if (c == '"') o += "\\\""; else o += c; }
    return o + "\"";
}

// 把多行文本框拆成多个带引号的参数
static std::string lines_to_args(const char* text) {
    std::stringstream ss(text); std::string line, out;
    while (std::getline(ss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) out += " " + q(line);
    }
    return out;
}

// ---------------- 界面状态 ----------------
struct UI {
    char eio[512] = "";
    // 训练
    int gens = 20, epochs = 10, agents = 3;
    float mature = 0.0f, threshold = 0.45f;
    bool fill = false, free_mode = false, guard = true, reason = true, resume = false;
    char out_dir[256] = "runs/eio";
    // 知识
    char roots[512] = "";
    char topic[128] = "学习";
    char query[256] = "";
    char add_text[4096] = "";
    // 老师 API
    char base_url[256] = "https://api.openai.com/v1";
    char model[128] = "gpt-4o-mini";
    char api_key[256] = "";
    char t_topic[128] = "老师";
    char t_prompts[8192] = "遇到不会的题怎么办\n怎样记住英语单词\n考试紧张怎么办";
    // 问
    char a_cat[128] = "学习";
    char a_prompt[512] = "遇到不会的题怎么办";
    int a_n = 3;
    bool a_web = false;
    // 推理
    char r_topic[128] = "学习";
    char r_must[128] = "";
};

static void style() {
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    s.WindowRounding = 10; s.FrameRounding = 7; s.GrabRounding = 7; s.TabRounding = 7;
    s.ChildRounding = 8; s.PopupRounding = 8; s.ScrollbarRounding = 8;
    s.WindowPadding = ImVec2(16, 14); s.FramePadding = ImVec2(10, 6); s.ItemSpacing = ImVec2(10, 8);
    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.07f, 0.08f, 0.10f, 1);
    c[ImGuiCol_ChildBg] = ImVec4(0.10f, 0.11f, 0.14f, 1);
    c[ImGuiCol_FrameBg] = ImVec4(0.14f, 0.16f, 0.20f, 1);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.18f, 0.21f, 0.27f, 1);
    c[ImGuiCol_Button] = ImVec4(0.20f, 0.42f, 0.95f, 1);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.30f, 0.52f, 1.00f, 1);
    c[ImGuiCol_ButtonActive] = ImVec4(0.15f, 0.35f, 0.85f, 1);
    c[ImGuiCol_Tab] = ImVec4(0.12f, 0.13f, 0.17f, 1);
    c[ImGuiCol_TabHovered] = ImVec4(0.25f, 0.45f, 0.95f, 1);
    c[ImGuiCol_TabSelected] = ImVec4(0.20f, 0.40f, 0.90f, 1);
    c[ImGuiCol_Header] = ImVec4(0.18f, 0.30f, 0.60f, 1);
    c[ImGuiCol_CheckMark] = ImVec4(0.45f, 0.75f, 1.0f, 1);
    c[ImGuiCol_SliderGrab] = ImVec4(0.40f, 0.62f, 1.0f, 1);
}

static void load_font(ImGuiIO& io) {
    const char* paths[] = {
        "C:\\Windows\\Fonts\\msyh.ttc", "C:\\Windows\\Fonts\\msyh.ttf", "C:\\Windows\\Fonts\\simhei.ttf",
        "C:\\Windows\\Fonts\\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc"};
    for (const char* p : paths) {
        std::ifstream f(p);
        if (f.good()) {
            ImFontConfig cfg; cfg.OversampleH = 1; cfg.OversampleV = 1; cfg.PixelSnapH = true;
            io.Fonts->TexDesiredWidth = 4096;
            io.Fonts->AddFontFromFileTTF(p, 18.0f, &cfg, io.Fonts->GetGlyphRangesChineseFull());
            return;
        }
    }
    io.Fonts->AddFontDefault();
}

static void help_text() {
    ImGui::TextWrapped(
        "E-IO 是什么？\n"
        "一个让普通人在自己电脑上、几乎零成本训练一个「会自己拼句子」的小模型的工具。不用显卡、不用服务器、不用付费，CPU 就能跑。\n\n"
        "它怎么运作（大白话）：\n"
        "1. 喂资料：示例数据、你电脑里的文本、上网搜到的网页、或外部 AI 老师写的答案，都存进硬盘上的知识库。\n"
        "2. 拆成小块：资料被拆成「词组」和「完整分句」，放进一个池子。\n"
        "3. 出题：知识库里的句子被切成「前半句 → 后半句」，前半句当题目，后半句当答案（答案藏起来）。\n"
        "4. 拼答案：3 个智能体各自从池子里挑词组/分句，拼成一句话。\n"
        "5. 打分：评审看拼出来的话「意思像不像答案」（不要求一字不差）、读不读得通、有没有自己的风格。\n"
        "6. 互相学：每个智能体看自己和最强的差距，往好的方向调；落后太多的被淘汰，换成最强者的变异后代。\n"
        "7. 推理：从一个随便的方向开始拼，每一步量「离目标还有多远」，变近就留下，一步步迭代；智能体自己也会估计哪条答案最近，自己选。\n"
        "8. 防骗：留一些题永远不给它训练，换一个考官打分；分数涨了但隐藏考题变差，就判定在钻空子，退回上一个好版本。\n\n"
        "为什么要 EXE 和这个客户端？\n"
        "让不会写代码的人也能用：双击打开，填几个框，点按钮就训练。外部 API 可以随便接（OpenAI、DeepSeek、通义、Kimi、OpenRouter、本机 Ollama），"
        "让大模型当老师写答案，你的小模型拿这些答案来学，训练出属于你自己的模型。\n\n"
        "文件放哪：E-IO-Studio.exe 和 E-IO.exe 放同一个文件夹。训练结果在 runs/，知识库在 eio_data/store.db，都在你自己电脑上。");
}

int main() {
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
    GLFWwindow* win = glfwCreateWindow(1180, 820, "E-IO Studio", nullptr, nullptr);
    if (!win) return 1;
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = "eio_studio.ini";
    load_font(io);
    style();
    ImGui_ImplGlfw_InitForOpenGL(win, true);
    ImGui_ImplOpenGL3_Init("#version 130");

    Runner R;
    UI u;
#ifdef _WIN32
    std::snprintf(u.eio, sizeof(u.eio), "%s\\E-IO.exe", exe_dir().c_str());
#else
    std::snprintf(u.eio, sizeof(u.eio), "./E-IO");
#endif
    set_env("PYTHONIOENCODING", "utf-8");
    R.append("E-IO Studio " + std::string(kVersion) + " 已就绪。第一次用：点「训练」页的「生成示例数据」，再点「开始训练」。\n");

    auto E = [&]() { return q(u.eio); };

    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);

        ImGui::TextColored(ImVec4(0.55f, 0.75f, 1, 1), "E-IO Studio");
        ImGui::SameLine();
        ImGui::TextDisabled("v%s · 普通人也能低成本训练自己的模型", kVersion);
        ImGui::SameLine(ImGui::GetWindowWidth() - 260);
        if (R.busy) {
            ImGui::TextColored(ImVec4(1, 0.8f, 0.3f, 1), "运行中：%s", R.current.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("停止")) R.stop();
        } else {
            ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.5f, 1), "空闲");
        }

        float logh = ImGui::GetContentRegionAvail().y * 0.38f;
        ImGui::BeginChild("top", ImVec2(0, -logh), false);
        if (ImGui::BeginTabBar("tabs")) {
            if (ImGui::BeginTabItem("说明")) {
                ImGui::BeginChild("help", ImVec2(0, 0), true);
                help_text();
                ImGui::EndChild();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("训练")) {
                ImGui::InputText("E-IO.exe 位置", u.eio, sizeof(u.eio));
                ImGui::SliderInt("代数（轮）", &u.gens, 1, 200);
                ImGui::SliderInt("每代练几遍", &u.epochs, 1, 50);
                ImGui::SliderInt("智能体个数", &u.agents, 1, 8);
                ImGui::SliderFloat("推理门槛（0 = 没有门槛）", &u.mature, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("算'成功'的意思分", &u.threshold, 0.1f, 0.9f, "%.2f");
                ImGui::Checkbox("知识不够自动补（硬盘→网络）", &u.fill); ImGui::SameLine();
                ImGui::Checkbox("自由篡改模式", &u.free_mode); ImGui::SameLine();
                ImGui::Checkbox("防骗评审", &u.guard); ImGui::SameLine();
                ImGui::Checkbox("推理", &u.reason); ImGui::SameLine();
                ImGui::Checkbox("接着上次练", &u.resume);
                ImGui::InputText("保存到", u.out_dir, sizeof(u.out_dir));
                if (ImGui::Button("生成示例数据")) R.run(E() + " init", "生成示例数据");
                ImGui::SameLine();
                if (ImGui::Button("开始训练", ImVec2(160, 0))) {
                    char b[512];
                    std::snprintf(b, sizeof(b), " train --generations %d --gen-epochs %d --agents %d --mature %.2f --threshold %.2f --out %s",
                                  u.gens, u.epochs, u.agents, u.mature, u.threshold, q(u.out_dir).c_str());
                    std::string c = E() + b;
                    if (u.fill) c += " --fill";
                    if (u.free_mode) c += " --free --keep-mutations";
                    if (!u.guard) c += " --no-guard";
                    if (!u.reason) c += " --no-reason";
                    if (u.resume) c += " --resume";
                    R.run(c, "训练");
                }
                ImGui::SameLine();
                if (ImGui::Button("训练报告")) R.run(E() + " report --run " + q(u.out_dir), "报告");
                ImGui::SameLine();
                if (ImGui::Button("篡改实验报告")) R.run(E() + " mutations --run " + q(u.out_dir), "篡改报告");
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("知识库")) {
                ImGui::InputText("类型（话题）", u.topic, sizeof(u.topic));
                ImGui::SeparatorText("导入自己电脑上的文本");
                ImGui::InputText("文件夹（可多个，用空格隔开）", u.roots, sizeof(u.roots));
                if (ImGui::Button("导入文件夹")) R.run(E() + " local --roots " + q(u.roots), "导入文件夹");
                ImGui::SeparatorText("上网搜索 → 存硬盘");
                ImGui::InputText("搜索词", u.query, sizeof(u.query));
                if (ImGui::Button("搜索并保存")) R.run(E() + " search -t " + q(u.topic) + " " + q(u.query), "搜索");
                ImGui::SeparatorText("手动加句子（一行一句）");
                ImGui::InputTextMultiline("##add", u.add_text, sizeof(u.add_text), ImVec2(-1, 90));
                if (ImGui::Button("加入知识库")) R.run(E() + " store --add " + q(u.topic) + lines_to_args(u.add_text), "加入");
                ImGui::SameLine();
                if (ImGui::Button("查看知识库")) R.run(E() + " store --show 5", "查看");
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("外部 API 老师")) {
                ImGui::TextWrapped("任何 OpenAI 兼容接口都能接：OpenAI、DeepSeek (https://api.deepseek.com/v1)、通义、Kimi、OpenRouter、本机 Ollama (http://localhost:11434/v1)。"
                                   "老师给每道题写一句答案 → 存进知识库 → 你的模型拿来训练。钥匙只放进这次运行的环境变量，不写进文件。");
                ImGui::InputText("接口地址", u.base_url, sizeof(u.base_url));
                ImGui::InputText("模型名", u.model, sizeof(u.model));
                ImGui::InputText("API Key", u.api_key, sizeof(u.api_key), ImGuiInputTextFlags_Password);
                ImGui::InputText("存到哪个类型", u.t_topic, sizeof(u.t_topic));
                ImGui::Text("题目（一行一题）");
                ImGui::InputTextMultiline("##tp", u.t_prompts, sizeof(u.t_prompts), ImVec2(-1, 120));
                std::string base = E() + " teacher --base-url " + q(u.base_url) + " --model " + q(u.model);
                if (ImGui::Button("测试连接")) { set_env("E_IO_API_KEY", u.api_key); R.run(base + " --test", "测试 API"); }
                ImGui::SameLine();
                if (ImGui::Button("让老师写答案")) {
                    set_env("E_IO_API_KEY", u.api_key);
                    R.run(base + " -t " + q(u.t_topic) + " -p" + lines_to_args(u.t_prompts), "老师写答案");
                }
                ImGui::SameLine();
                if (ImGui::Button("写完直接训练")) {
                    set_env("E_IO_API_KEY", u.api_key);
                    R.run(base + " -t " + q(u.t_topic) + " -p" + lines_to_args(u.t_prompts), "老师写答案");
                    std::thread([&R, &u, E]() {
                        while (R.busy) std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        char b[256];
                        std::snprintf(b, sizeof(b), " train --generations %d --gen-epochs %d --mature 0 --out %s", u.gens, u.epochs, q(u.out_dir).c_str());
                        R.run(E() + b, "训练");
                    }).detach();
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("问它")) {
                ImGui::InputText("类型", u.a_cat, sizeof(u.a_cat));
                ImGui::InputText("问题", u.a_prompt, sizeof(u.a_prompt));
                ImGui::SliderInt("回答几条", &u.a_n, 1, 10);
                ImGui::Checkbox("知识不够允许上网补", &u.a_web);
                if (ImGui::Button("直接生成")) {
                    char b[64]; std::snprintf(b, sizeof(b), " -n %d", u.a_n);
                    R.run(E() + " gen --run " + q(u.out_dir) + " -c " + q(u.a_cat) + " -p " + q(u.a_prompt) + b, "生成");
                }
                ImGui::SameLine();
                if (ImGui::Button("问（先补知识再答）")) {
                    char b[64]; std::snprintf(b, sizeof(b), " -n %d", u.a_n);
                    std::string c = E() + " ask --run " + q(u.out_dir) + " -c " + q(u.a_cat) + " -p " + q(u.a_prompt) + b;
                    if (!u.a_web) c += " --no-web";
                    R.run(c, "问");
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("推理")) {
                ImGui::InputText("类型", u.r_topic, sizeof(u.r_topic));
                ImGui::InputText("必须包含的词（可空）", u.r_must, sizeof(u.r_must));
                if (ImGui::Button("推理：篡改后意思为什么变了")) {
                    std::string c = E() + " reason -t " + q(u.r_topic) + " --run " + q(u.out_dir) + " --no-train";
                    if (u.r_must[0]) c += " --must " + q(u.r_must);
                    R.run(c, "推理");
                }
                ImGui::SameLine();
                if (ImGui::Button("视角：价值 vs 风险")) R.run(E() + " aspects -t " + q(u.r_topic), "视角");
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        ImGui::EndChild();

        ImGui::SeparatorText("运行日志");
        if (ImGui::SmallButton("清空日志")) R.clear();
        ImGui::BeginChild("log", ImVec2(0, 0), true, ImGuiWindowFlags_HorizontalScrollbar);
        {
            std::lock_guard<std::mutex> g(R.mu);
            ImGui::TextUnformatted(R.log.c_str());
        }
        if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 20) ImGui::SetScrollHereY(1.0f);
        ImGui::EndChild();
        ImGui::End();

        ImGui::Render();
        int w, h;
        glfwGetFramebufferSize(win, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.07f, 0.08f, 0.10f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(win);
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
