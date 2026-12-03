#!/usr/bin/env python3
"""导出后脱敏：把快照里的真实云凭据替换成占位符。

为什么需要：源仓里 `01_/tools/demo/tos_utils.py` 硬编码了火山引擎 TOS 的 AK/SK，
GitHub Push Protection 会直接拒收（GH013）。脱敏必须在导出脚本里做，否则重导又会带回来。

注意：本文件**不写死任何密钥值**，只按「前缀特征 + 键名上下文」替换，避免二次泄露。

用法: python3 tools/redact_secrets.py <仓库根目录>
"""
import os
import re
import sys

# 只处理文本类文件，避免破坏二进制
TEXT_EXT = {'.py', '.c', '.cc', '.cpp', '.h', '.hpp', '.json', '.yaml', '.yml',
            '.conf', '.sh', '.txt', '.md', '.ini', '.cfg', '.proto'}

PATS = [
    # 阿里云 AK 有固定前缀 LTAI
    (re.compile(r'LTAI[0-9A-Za-z]{8,}'), 'REDACTED_ALIYUN_AK'),
    # 火山引擎 AK 有固定前缀 AKLT
    (re.compile(r'AKLT[0-9A-Za-z]{8,}'), 'REDACTED_VOLC_AK'),
    # 其余按「键名 = 值」的上下文替换（SK 没有可识别前缀，只能这样）
    (re.compile(r'(?m)^(\s*ak\s*=\s*).*$'), r"\g<1>'REDACTED_VOLC_AK'"),
    (re.compile(r'(?m)^(\s*sk\s*=\s*).*$'), r"\g<1>'REDACTED_VOLC_SK'"),
    (re.compile(r'("access_key_(?:id|secret)"\s*:\s*")[^"]*(")'),
     r'\g<1>REDACTED_ALIYUN_KEY\g<2>'),
    (re.compile(r'(access_key_(?:id|secret)\s*=\s*")[^"]*(")'),
     r'\g<1>REDACTED_ALIYUN_KEY\g<2>'),
]

# 兜底自检：替换完还不该出现的特征串
LEAK = re.compile(r'LTAI[0-9A-Za-z]{8,}|AKLT[0-9A-Za-z]{8,}|AKIA[0-9A-Z]{16}')


def redact(root):
    changed, leaks = 0, []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__')]
        for name in files:
            if os.path.splitext(name)[1].lower() not in TEXT_EXT:
                continue
            path = os.path.join(base, name)
            try:
                before = open(path, encoding='utf-8', errors='ignore').read()
            except OSError:
                continue
            after = before
            for pat, rep in PATS:
                after = pat.sub(rep, after)
            if after != before:
                open(path, 'w', encoding='utf-8').write(after)
                changed += 1
            if LEAK.search(after):
                leaks.append(os.path.relpath(path, root))
    return changed, leaks


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else '.'
    n, leaks = redact(root)
    print(f'脱敏: {n} 个文件')
    if leaks:
        print('!! 仍有疑似密钥残留，需人工确认:')
        for f in leaks[:20]:
            print('   ', f)
        sys.exit(1)
