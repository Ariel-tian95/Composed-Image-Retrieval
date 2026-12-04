"""Rebuild the runnable notebook from local sources; retain historical outputs."""
import ast
import json
from pathlib import Path

from common import ROOT, STUDY


def build():
    original = STUDY/'evidence/kaggle_20261203/notebook09a6e8d667.ipynb'
    notebook = json.loads(original.read_text(encoding='utf-8'))
    cell = notebook['cells'][3]
    tree = ast.parse(''.join(cell['source']))
    names = list(ast.literal_eval(tree.body[0].value))
    names += ['memberb_adapter.py', 'score_memberb.py']
    sources = {name: (STUDY/'scripts'/name).read_text(encoding='utf-8') for name in names}
    tail = ast.unparse(ast.Module(body=tree.body[1:], type_ignores=[]))
    package = {str(p.relative_to(ROOT)):p.read_text(encoding='utf-8')
               for p in sorted((ROOT/'attribute_recognition').rglob('*'))
               if p.is_file() and p.suffix in ('.py','.json','.txt','.md')}
    source = 'sources = '+repr(sources)+'\n'+tail+'\n'
    source += 'memberb_sources = '+repr(package)+'''\nfor name, text in memberb_sources.items():
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')
# Original four-class experiment remains the default. B needs six external .pt heads.
ATTRIBUTE_BACKEND = 'clip'
MEMBERB_PACKAGE = None  # Path to complete attribute_recognition, including heads/
'''
    cell['source'] = source.splitlines(True)
    run_cell = notebook['cells'][4]
    run_source = ''.join(run_cell['source'])
    run_source = run_source.replace("out=Path('/kaggle/working/sleeve-results')/str(n)",
        "out=Path('/kaggle/working/sleeve-results' if ATTRIBUTE_BACKEND == 'clip' else '/kaggle/working/memberb-results')/str(n)")
    run_source = run_source.replace("    with (out/'run.log').open('w') as log:",
        "    cmd += ['--attribute-backend', ATTRIBUTE_BACKEND]\n    if MEMBERB_PACKAGE is not None: cmd += ['--memberb-package', str(MEMBERB_PACKAGE)]\n    with (out/'run.log').open('w') as log:")
    run_cell['source'] = run_source.splitlines(True)
    notebook['cells'][6]['source'] = '''import shutil
from IPython.display import FileLink, display
result_root = '/kaggle/working/sleeve-results' if ATTRIBUTE_BACKEND == 'clip' else '/kaggle/working/memberb-results'
archive = shutil.make_archive(result_root, 'zip', result_root)
display(FileLink(archive))
print('Save Version with outputs to persist logs, features, rankings and metrics.')
'''.splitlines(True)
    # Replace the destructive, late repair with a read-only check. Historical
    # repair code and outputs remain byte-for-byte in the evidence notebook.
    notebook['cells'][8]['source'] = '''# Cache repair is already built into cell 3, before the first run.
assert 'def stable_transform_repr' in sources['feature_cache.py']
assert 'load_probability_cache' in sources['sleeve_pilot.py']
print('Cache repair is included in source; no cache deletion or manual patch needed.')
'''.splitlines(True)
    notebook['cells'][8]['outputs'] = []
    notebook['cells'][8]['execution_count'] = None
    notebook['cells'][0]['source'] = '''# 袖长实验：已内置缓存修复

默认保留原实验的 seed=20261203、weight=0.02、四类 CLIP 代理及 A/B/C 对照，不启用 IVS。
挂载原历史数据与核验检查点、启用 GPU 后可从头 Run All。缓存修复已包含在源码写入单元格，无需手动补丁或删除缓存。

下方输出来自下载 Notebook 的历史执行（2 条与 32 条），不是修订版的新执行结果。
原文件、失败诊断及修复单元格原样保存在 evidence/kaggle_20261203/。
成员 B 为可选后端，需提供独立六头文件；历史训练编码器等价性和 FashionIQ 准确率仍待验证。
'''.splitlines(True)
    notebook['metadata']['sleeve_revision'] = dict(saved_outputs='historical Kaggle execution, not a new run',
                                                 repair_integrated_before_execution=True)
    for i, cell in enumerate(notebook['cells']):
        cell.setdefault('id', f'sleeve-{i}')
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), '<notebook>', 'exec')
    path = STUDY/'sleeve_kaggle.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(path)


if __name__ == '__main__':
    build()
