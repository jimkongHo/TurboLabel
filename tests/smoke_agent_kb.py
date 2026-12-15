# -*- coding: utf-8 -*-
"""AI 助理工具手册问答（agent_kb）冒烟测试：切条 / 检索 / 参考块 / 门控 / 缓存。

不依赖 Qt 与网络：先用真实知识库做检索 sanity，再用临时知识库验证
表头剔除、代码围栏跳过、Dock 位置中性化、章节目录兜底与签名缓存重建。
运行（在项目根目录）：python tests/smoke_agent_kb.py
"""
import os
import sys
import tempfile
import time

# 脚本位于 tests/，被测模块在项目根目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent_kb as k

FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def main():
    # ---- A. 真实知识库 sanity ----
    info = k.index_info()
    check("真实知识库已索引", info["blocks"] > 0 and not info["error"])
    hits = k.retrieve("锁定标签在哪")
    check("锁定问题命中锁定章节", bool(hits) and "锁定" in hits[0]["path"])
    hits = k.retrieve("反馈窗口怎么打开")
    check("反馈窗口问题命中反馈窗口章节", bool(hits) and "反馈窗口" in hits[0]["path"])
    ref = k.compose_reference("锁定标签在哪")
    check("参考块带工具手册标题与内容", ref.startswith("【工具手册参考") and "锁定" in ref)
    check("参考块含面板位置中性化提示", "位于左侧 / 右侧" in ref)
    check("闲聊不判为工具问题", not k.is_tool_query("今天天气怎么样"))
    check("闲聊无检索命中", k.retrieve("今天天气怎么样") == [])
    check("闲聊不注入参考块", k.compose_reference("今天天气怎么样") == "")

    # ---- B. 临时知识库：切条细节 / 目录兜底 / 缓存 ----
    tmp = tempfile.mkdtemp(prefix="tl_kb_smoke_")
    f1 = os.path.join(tmp, "甲册.md")
    f2 = os.path.join(tmp, "乙册.md")
    with open(f1, "w", encoding="utf-8") as f:
        f.write(
            "# 章一\n"
            "## 节甲\n"
            "| 控件 | 功能介绍 |\n"
            "| --- | --- |\n"
            "| 测试按钮 | 用于测试的功能 |\n"
            "\n"
            "| 工具 | 进入方式 | 操作 |\n"
            "| --- | --- | --- |\n"
            "| 测量工具 | 菜单 | 点击两点 |\n"
            "\n"
            "正文段落一二三四五六七八。\n"
            "\n"
            "```\n"
            "这段代码不应被索引\n"
            "```\n"
            "\n"
            "## 某面板（默认停靠右侧，可拖动）\n"
            "面板里的说明文字一二三四。\n"
        )
    with open(f2, "w", encoding="utf-8") as f:
        f.write("# 章二\n## 节丙\n另一册的知识点甲乙丙丁。\n")

    old_root = k.KB_ROOT
    try:
        k.KB_ROOT = tmp
        info = k.index_info()
        check("临时库两文件均索引", info["files"] == 2 and info["blocks"] > 0)
        bodies = [b["body"] for b in k._STORE.blocks]
        check("表头行被剔除", not any(b.startswith("控件：功能介绍")
                                      or b.startswith("工具 / 进入方式") for b in bodies))
        check("两列表格数据行成条", "测试按钮：用于测试的功能" in bodies)
        check("三列表格数据行成条", "测量工具 / 菜单：点击两点" in bodies)
        check("代码围栏内容不索引", not any("这段代码不应被索引" in b for b in bodies))
        paths = [b["path"] for b in k._STORE.blocks]
        check("来源路径抹掉Dock右侧位置",
              any("某面板" in p for p in paths)
              and not any("右侧" in p for p in paths))
        check("章节目录按章分组", any("章一" in t for t in k._STORE.outline)
              and any("章二" in t for t in k._STORE.outline))
        # 工具问题但临时库无对应词 → 章节目录兜底
        check("快捷键判为工具问题", k.is_tool_query("快捷键在哪"))
        ref = k.compose_reference("快捷键在哪")
        check("无精确命中给章节目录兜底", "章节目录" in ref and "章一" in ref)
        # 签名缓存：改动文件后重建
        n0 = len(k._STORE.blocks)
        time.sleep(0.02)
        with open(f2, "a", encoding="utf-8") as f:
            f.write("\n追加的全新知识点戊己庚辛壬癸。\n")
        info = k.index_info()
        check("文件变化触发索引重建", len(k._STORE.blocks) > n0)
        check("重建后可检索新增内容", bool(k.retrieve("全新知识点戊己庚辛")))
    finally:
        k.KB_ROOT = old_root
        k._STORE.ensure(old_root)  # 还原真实库索引，避免影响后续调用
        for p in (f1, f2):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass

    if FAILS:
        print(f"\n{len(FAILS)} 项失败：{FAILS}")
        sys.exit(1)
    print("\n全部通过")


if __name__ == "__main__":
    main()