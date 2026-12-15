# 提供商 Logo（SVG）
来源：@lobehub/icons（https://github.com/lobehub/lobe-icons），MIT License。
例外：agnes-color.svg 为 Agnes（agnes-ai.com）官方图标，随内置提供商 Agnes 一并提供。
通过 npmmirror 镜像下载：@lobehub/icons-static-svg/icons/<name>-color.svg

命名规则：<图标名>-color.svg。图标名与识别关键词的对应关系写在
label_agent_window._LOGO_MATCHERS 中，按「提供商 ID → 名称关键词 → API 地址域名」依次匹配，
因此自定义提供商只要名称或地址指向同一家的接口，也能显示对应 Logo。
没有匹配项时程序自动退回首字母徽标（label_agent_window.provider_logo_pixmap）。
新增一家厂商：下载 SVG 放到本目录，并在 _LOGO_MATCHERS 增加一行。
