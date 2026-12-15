"""
将典型 json.load/json.dump + os.walk 脚本转为 Agent files 写法。

支持：
1. 函数模板：def foo(path): load + body + dump，模块级 os.walk 调用
2. 内联模板（阶段 A）：os.walk 循环内直接 load / 改 / dump
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple


@dataclass
class _JsonFileFuncPattern:
    func_name: str
    path_param: str
    data_var: str
    original_func: ast.FunctionDef
    middle_body: List[ast.stmt]
    sample_call: ast.Call


@dataclass
class _WalkCallSite:
    loop_index: int
    path_join_root: str
    path_join_file: str
    host_func: Optional[ast.FunctionDef] = None


@dataclass
class _InlineWalkPattern:
    outer_loop_index: int
    root_name: str
    file_name: str
    walk_files_name: str
    data_var: str
    path_var: Optional[str]
    middle_body: List[ast.stmt] = field(default_factory=list)
    host_func: Optional[ast.FunctionDef] = None


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _is_attr(node: ast.AST, base: str, attr: str) -> bool:
    return isinstance(node, ast.Attribute) and _is_name(node.value, base) and node.attr == attr


def _is_os_path_splitext(func_node: ast.AST) -> bool:
    if not isinstance(func_node, ast.Attribute) or func_node.attr != "splitext":
        return False
    path_attr = func_node.value
    return isinstance(path_attr, ast.Attribute) and path_attr.attr == "path" and _is_name(path_attr.value, "os")


def _open_mode_is_read(mode_node: ast.AST) -> bool:
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        mode = mode_node.value
        return "r" in mode and "w" not in mode and "+" not in mode
    return False


def _open_mode_is_write(mode_node: ast.AST) -> bool:
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        mode = mode_node.value
        return "w" in mode or "+" in mode
    return False


def _is_json_ext_constant(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return value.lower().strip(".") == "json"


def _is_json_file_filter(test: ast.AST, file_var: str) -> bool:
    if isinstance(test, ast.Call):
        func = test.func
        if isinstance(func, ast.Attribute) and func.attr == "endswith":
            base = func.value
            if isinstance(base, ast.Name) and base.id == file_var:
                if test.args and isinstance(test.args[0], ast.Constant):
                    return _is_json_ext_constant(test.args[0].value)
            if (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Attribute)
                and base.func.attr == "lower"
                and isinstance(base.func.value, ast.Name)
                and base.func.value.id == file_var
            ):
                if test.args and isinstance(test.args[0], ast.Constant):
                    return _is_json_ext_constant(test.args[0].value)
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        right = test.comparators[0] if test.comparators else None
        if isinstance(right, ast.Constant) and _is_json_ext_constant(right.value):
            return _is_splitext_json_expr(test.left, file_var)
    return False


def _is_splitext_json_expr(node: ast.AST, file_var: str) -> bool:
    target = node
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "lower":
        target = node.func.value
    if not isinstance(target, ast.Subscript):
        return False
    val = target.value
    if not isinstance(val, ast.Call) or not _is_os_path_splitext(val.func):
        return False
    if len(val.args) != 1 or not _is_name(val.args[0], file_var):
        return False
    sl = target.slice
    return isinstance(sl, ast.Constant) and sl.value in (1, -1)


def _is_open_read(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Name) or call.func.id != "open":
        return False
    if len(call.args) >= 2:
        return _open_mode_is_read(call.args[1])
    return True


def _is_open_write(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Name) or call.func.id != "open":
        return False
    if len(call.args) >= 2:
        return _open_mode_is_write(call.args[1])
    return False


def _path_expr_matches(
    expr: ast.AST,
    root_name: str,
    file_name: str,
    path_names: Set[str],
) -> bool:
    if isinstance(expr, ast.Call) and _is_path_join_to_root_file(expr, root_name, file_name):
        return True
    return isinstance(expr, ast.Name) and expr.id in path_names


def _parse_json_load_with(stmt: ast.stmt, path_param: str) -> Optional[str]:
    if not isinstance(stmt, ast.With) or len(stmt.body) < 1:
        return None
    if not isinstance(stmt.body[0], ast.Assign):
        return None
    assign = stmt.body[0]
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    data_var = assign.targets[0].id
    if not isinstance(assign.value, ast.Call) or not _is_attr(assign.value.func, "json", "load"):
        return None
    if len(assign.value.args) != 1 or not isinstance(assign.value.args[0], ast.Name):
        return None
    fh_var = assign.value.args[0].id
    if len(stmt.items) != 1 or not isinstance(stmt.items[0].context_expr, ast.Call):
        return None
    open_call = stmt.items[0].context_expr
    if not _is_open_read(open_call) or not _is_name(open_call.args[0], path_param):
        return None
    if stmt.items[0].optional_vars is None or not _is_name(stmt.items[0].optional_vars, fh_var):
        return None
    return data_var


def _parse_json_load_with_flex(
    stmt: ast.stmt,
    root_name: str,
    file_name: str,
    path_names: Set[str],
) -> Optional[Tuple[str, List[ast.stmt]]]:
    if not isinstance(stmt, ast.With) or not stmt.body:
        return None
    if not isinstance(stmt.body[0], ast.Assign):
        return None
    assign = stmt.body[0]
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    data_var = assign.targets[0].id
    if not isinstance(assign.value, ast.Call) or not _is_attr(assign.value.func, "json", "load"):
        return None
    if len(assign.value.args) != 1 or not isinstance(assign.value.args[0], ast.Name):
        return None
    fh_var = assign.value.args[0].id
    if len(stmt.items) != 1 or not isinstance(stmt.items[0].context_expr, ast.Call):
        return None
    open_call = stmt.items[0].context_expr
    if not _is_open_read(open_call):
        return None
    if not _path_expr_matches(open_call.args[0], root_name, file_name, path_names):
        return None
    if stmt.items[0].optional_vars is None or not _is_name(stmt.items[0].optional_vars, fh_var):
        return None
    return data_var, list(stmt.body[1:])


def _parse_json_dump_with(stmt: ast.stmt, path_param: str, data_var: str) -> bool:
    if not isinstance(stmt, ast.With) or len(stmt.body) != 1:
        return False
    body0 = stmt.body[0]
    if not isinstance(body0, ast.Expr) or not isinstance(body0.value, ast.Call):
        return False
    dump_call = body0.value
    if not _is_attr(dump_call.func, "json", "dump") or len(dump_call.args) < 2:
        return False
    if not isinstance(dump_call.args[0], ast.Name) or dump_call.args[0].id != data_var:
        return False
    if not isinstance(dump_call.args[1], ast.Name):
        return False
    fh_var = dump_call.args[1].id
    if len(stmt.items) != 1 or not isinstance(stmt.items[0].context_expr, ast.Call):
        return False
    open_call = stmt.items[0].context_expr
    if not _is_open_write(open_call) or not _is_name(open_call.args[0], path_param):
        return False
    return stmt.items[0].optional_vars is not None and _is_name(stmt.items[0].optional_vars, fh_var)


def _parse_json_dump_with_flex(
    stmt: ast.stmt,
    data_var: str,
    root_name: str,
    file_name: str,
    path_names: Set[str],
) -> bool:
    if not isinstance(stmt, ast.With) or len(stmt.body) != 1:
        return False
    body0 = stmt.body[0]
    if not isinstance(body0, ast.Expr) or not isinstance(body0.value, ast.Call):
        return False
    dump_call = body0.value
    if not _is_attr(dump_call.func, "json", "dump") or len(dump_call.args) < 2:
        return False
    if not isinstance(dump_call.args[0], ast.Name) or dump_call.args[0].id != data_var:
        return False
    if len(stmt.items) != 1 or not isinstance(stmt.items[0].context_expr, ast.Call):
        return False
    open_call = stmt.items[0].context_expr
    if not _is_open_write(open_call):
        return False
    return _path_expr_matches(open_call.args[0], root_name, file_name, path_names)


def _names_referenced(stmts: Sequence[ast.stmt], names: Set[str]) -> Set[str]:
    found: Set[str] = set()
    for node in ast.walk(ast.Module(body=list(stmts), type_ignores=[])):
        if isinstance(node, ast.Name) and node.id in names:
            found.add(node.id)
    return found


def _find_json_file_function(tree: ast.Module) -> Optional[_JsonFileFuncPattern]:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.args.args:
            parsed = _parse_function_load_dump(node)
            if parsed:
                return parsed
    return None


def _flatten_try_body(stmts: Sequence[ast.stmt]) -> List[ast.stmt]:
    out: List[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Try):
            out.extend(stmt.body)
        else:
            out.append(stmt)
    return out


def _parse_function_load_dump(func: ast.FunctionDef) -> Optional[_JsonFileFuncPattern]:
    path_param = func.args.args[0].arg
    stmts = _flatten_try_body(func.body)

    combined = _parse_combined_with_load_write(stmts, path_param)
    if combined:
        data_var, middle = combined
        return _JsonFileFuncPattern(
            func_name=func.name,
            path_param=path_param,
            data_var=data_var,
            original_func=func,
            middle_body=middle,
            sample_call=ast.Call(func=ast.Name(id=func.name, ctx=ast.Load()), args=[], keywords=[]),
        )

    load_idx = -1
    data_var = ""
    for i, stmt in enumerate(stmts):
        if isinstance(stmt, ast.With):
            dv = _parse_json_load_with(stmt, path_param)
            if dv:
                load_idx = i
                data_var = dv
                break
    if load_idx < 0:
        return None

    dump_idx = -1
    dump_var = data_var
    for j in range(len(stmts) - 1, load_idx, -1):
        if isinstance(stmts[j], ast.With):
            stmt = stmts[j]
            if isinstance(stmt, ast.With) and len(stmt.body) == 1:
                b0 = stmt.body[0]
                if isinstance(b0, ast.Expr) and isinstance(b0.value, ast.Call):
                    c = b0.value
                    if _is_attr(c.func, "json", "dump") and isinstance(c.args[0], ast.Name):
                        if _parse_json_dump_with(stmt, path_param, c.args[0].id):
                            dump_idx = j
                            dump_var = c.args[0].id
                            break
        if dump_idx >= 0:
            break
    if dump_idx < 0:
        for j in range(load_idx + 1, len(stmts)):
            stmt = stmts[j]
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                c = stmt.value
                if isinstance(c.func, ast.Name) and len(c.args) >= 2:
                    if isinstance(c.args[0], ast.Name) and _is_name(c.args[1], path_param):
                        dump_idx = j
                        dump_var = c.args[0].id
                        break
    if dump_idx < 0:
        return None
    if dump_var != data_var:
        return None

    middle = stmts[load_idx + 1 : dump_idx]
    return _JsonFileFuncPattern(
        func_name=func.name,
        path_param=path_param,
        data_var=data_var,
        original_func=func,
        middle_body=middle,
        sample_call=ast.Call(func=ast.Name(id=func.name, ctx=ast.Load()), args=[], keywords=[]),
    )


def _parse_combined_with_load_write(
    stmts: Sequence[ast.stmt],
    path_param: str,
) -> Optional[Tuple[str, List[ast.stmt]]]:
    """单个 with open(r) 块内含 load、处理、write helper 调用。"""
    if len(stmts) != 1 or not isinstance(stmts[0], ast.With):
        return None
    stmt = stmts[0]
    if not stmt.body or not isinstance(stmt.body[0], ast.Assign):
        return None
    assign = stmt.body[0]
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    data_var = assign.targets[0].id
    if not isinstance(assign.value, ast.Call) or not _is_attr(assign.value.func, "json", "load"):
        return None
    if len(stmt.items) != 1 or not isinstance(stmt.items[0].context_expr, ast.Call):
        return None
    open_call = stmt.items[0].context_expr
    if not _is_open_read(open_call) or not _is_name(open_call.args[0], path_param):
        return None

    middle: List[ast.stmt] = []
    dump_found = False
    for b in stmt.body[1:]:
        if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call):
            c = b.value
            if isinstance(c.func, ast.Name) and len(c.args) >= 2:
                if isinstance(c.args[0], ast.Name) and c.args[0].id == data_var and _is_name(c.args[1], path_param):
                    dump_found = True
                    break
        if isinstance(b, ast.With) and _parse_json_dump_with(b, path_param, data_var):
            dump_found = True
            break
        middle.append(b)
    if not dump_found:
        return None
    return data_var, middle


def _is_os_walk(iter_node: ast.AST) -> bool:
    return isinstance(iter_node, ast.Call) and _is_attr(iter_node.func, "os", "walk")


def _is_os_path_join(func_node: ast.AST) -> bool:
    if not isinstance(func_node, ast.Attribute) or func_node.attr != "join":
        return False
    path_attr = func_node.value
    return isinstance(path_attr, ast.Attribute) and path_attr.attr == "path" and _is_name(path_attr.value, "os")


def _is_path_join_to_root_file(call: ast.Call, root_name: str, file_name: str) -> bool:
    if not _is_os_path_join(call.func) or len(call.args) != 2:
        return False
    return _is_name(call.args[0], root_name) and _is_name(call.args[1], file_name)


def _extract_func_call_from_if(
    body: Sequence[ast.stmt],
    func_name: str,
    file_var: str,
    root_name: str,
) -> Optional[ast.Call]:
    stmts = list(body)
    for i, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Name) and call.func.id == func_name and call.args:
                first = call.args[0]
                if isinstance(first, ast.Call) and _is_path_join_to_root_file(first, root_name, file_var):
                    return call
                if isinstance(first, ast.Name) and i > 0:
                    prev = stmts[i - 1]
                    if (
                        isinstance(prev, ast.Assign)
                        and len(prev.targets) == 1
                        and isinstance(prev.targets[0], ast.Name)
                        and prev.targets[0].id == first.id
                        and isinstance(prev.value, ast.Call)
                        and _is_path_join_to_root_file(prev.value, root_name, file_var)
                    ):
                        return call
        if isinstance(stmt, ast.If) and _is_json_file_filter(stmt.test, file_var):
            inner = _extract_func_call_from_if(stmt.body, func_name, file_var, root_name)
            if inner:
                return inner
    return None


def _find_walk_call_site(tree: ast.Module, pattern: _JsonFileFuncPattern) -> Optional[_WalkCallSite]:
    site = _find_walk_call_site_in_stmts(tree.body, pattern, None)
    if site:
        return site
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            site = _find_walk_call_site_in_stmts(node.body, pattern, node)
            if site:
                return site
    return None


def _find_walk_call_site_in_stmts(
    stmts: Sequence[ast.stmt],
    pattern: _JsonFileFuncPattern,
    host_func: Optional[ast.FunctionDef],
) -> Optional[_WalkCallSite]:
    func_name = pattern.func_name
    for idx, outer in enumerate(stmts):
        if not isinstance(outer, ast.For) or not _is_os_walk(outer.iter):
            continue
        if not isinstance(outer.target, ast.Tuple) or len(outer.target.elts) < 3:
            continue
        root_name = outer.target.elts[0].id if isinstance(outer.target.elts[0], ast.Name) else ""
        files_tuple_name = outer.target.elts[2].id if isinstance(outer.target.elts[2], ast.Name) else ""
        if not root_name or not files_tuple_name:
            continue
        for inner in outer.body:
            if not isinstance(inner, ast.For) or not isinstance(inner.target, ast.Name):
                continue
            file_name = inner.target.id
            if not isinstance(inner.iter, ast.Name) or inner.iter.id != files_tuple_name:
                continue
            call = None
            for stmt in inner.body:
                if isinstance(stmt, ast.If) and _is_json_file_filter(stmt.test, file_name):
                    call = _extract_func_call_from_if(stmt.body, func_name, file_name, root_name)
                    if call:
                        break
            if call is None or not call.args:
                continue
            pattern.sample_call = call
            return _WalkCallSite(
                loop_index=idx,
                path_join_root=root_name,
                path_join_file=file_name,
                host_func=host_func,
            )
    return None


def _extract_inline_io_body(
    body: Sequence[ast.stmt],
    root_name: str,
    file_name: str,
) -> Optional[_InlineWalkPattern]:
    stmts = list(body)
    if not stmts:
        return None

    load_idx = -1
    data_var = ""
    inside_with: List[ast.stmt] = []
    path_var: Optional[str] = None
    path_names: Set[str] = set()

    for i, stmt in enumerate(stmts):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and _is_path_join_to_root_file(stmt.value, root_name, file_name)
        ):
            path_var = stmt.targets[0].id
            path_names.add(path_var)
            continue
        if isinstance(stmt, ast.With):
            parsed = _parse_json_load_with_flex(stmt, root_name, file_name, path_names)
            if parsed:
                load_idx = i
                data_var, inside_with = parsed
                break

    if load_idx < 0:
        return None

    dump_idx = -1
    for j in range(len(stmts) - 1, load_idx, -1):
        if isinstance(stmts[j], ast.With) and _parse_json_dump_with_flex(
            stmts[j], data_var, root_name, file_name, path_names
        ):
            dump_idx = j
            break
    if dump_idx < 0:
        return None

    before_load = [s for s in stmts[:load_idx] if not (
        isinstance(s, ast.Assign) and path_var
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id == path_var
    )]
    middle = list(stmts[load_idx + 1 : dump_idx]) + inside_with

    return _InlineWalkPattern(
        outer_loop_index=-1,
        root_name=root_name,
        file_name=file_name,
        walk_files_name="",
        data_var=data_var,
        path_var=path_var,
        middle_body=before_load + middle,
    )


def _match_inline_on_outer_for(outer: ast.For) -> Optional[_InlineWalkPattern]:
    if not _is_os_walk(outer.iter):
        return None
    if not isinstance(outer.target, ast.Tuple) or len(outer.target.elts) < 3:
        return None
    root_name = outer.target.elts[0].id if isinstance(outer.target.elts[0], ast.Name) else ""
    files_tuple_name = outer.target.elts[2].id if isinstance(outer.target.elts[2], ast.Name) else ""
    if not root_name or not files_tuple_name:
        return None
    for inner in outer.body:
        if not isinstance(inner, ast.For) or not isinstance(inner.target, ast.Name):
            continue
        file_name = inner.target.id
        if not isinstance(inner.iter, ast.Name) or inner.iter.id != files_tuple_name:
            continue
        candidate_bodies: List[Sequence[ast.stmt]] = []
        for stmt in inner.body:
            if isinstance(stmt, ast.If) and _is_json_file_filter(stmt.test, file_name):
                candidate_bodies.append(stmt.body)
        if not candidate_bodies:
            candidate_bodies.append(inner.body)
        for body in candidate_bodies:
            parsed = _extract_inline_io_body(body, root_name, file_name)
            if not parsed:
                continue
            parsed.walk_files_name = files_tuple_name
            if _names_referenced(parsed.middle_body, {files_tuple_name}):
                continue
            return parsed
    return None


def _find_inline_walk_pattern(tree: ast.Module) -> Optional[_InlineWalkPattern]:
    for idx, outer in enumerate(tree.body):
        if not isinstance(outer, ast.For):
            continue
        parsed = _match_inline_on_outer_for(outer)
        if parsed:
            parsed.outer_loop_index = idx
            return parsed
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for idx, stmt in enumerate(node.body):
            if not isinstance(stmt, ast.For):
                continue
            parsed = _match_inline_on_outer_for(stmt)
            if parsed:
                parsed.outer_loop_index = idx
                parsed.host_func = node
                return parsed
    return None


def _item_path_subscript() -> ast.Subscript:
    return ast.Subscript(
        value=ast.Name(id="item", ctx=ast.Load()),
        slice=ast.Constant(value="path"),
        ctx=ast.Load(),
    )


def _item_data_subscript() -> ast.Subscript:
    return ast.Subscript(
        value=ast.Name(id="item", ctx=ast.Load()),
        slice=ast.Constant(value="data"),
        ctx=ast.Load(),
    )


def _build_item_function(pattern: _JsonFileFuncPattern) -> ast.FunctionDef:
    orig = pattern.original_func
    new_body: List[ast.stmt] = [
        ast.Assign(targets=[ast.Name(id=pattern.path_param, ctx=ast.Store())], value=_item_path_subscript()),
        ast.Assign(targets=[ast.Name(id=pattern.data_var, ctx=ast.Store())], value=_item_data_subscript()),
    ]
    new_body.extend(pattern.middle_body)
    return ast.FunctionDef(
        name=pattern.func_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="item", annotation=None), *orig.args.args[1:]],
            kwonlyargs=orig.args.kwonlyargs,
            kw_defaults=orig.args.kw_defaults,
            defaults=orig.args.defaults,
        ),
        body=new_body,
        decorator_list=orig.decorator_list,
        returns=orig.returns,
        type_comment=getattr(orig, "type_comment", None),
    )


def _build_files_func_loop(pattern: _JsonFileFuncPattern) -> ast.For:
    sample = pattern.sample_call
    call_args: List[ast.expr] = [ast.Name(id="item", ctx=ast.Load())]
    if len(sample.args) > 1:
        call_args.extend(sample.args[1:])
    return ast.For(
        target=ast.Name(id="item", ctx=ast.Store()),
        iter=ast.Name(id="files", ctx=ast.Load()),
        body=[
            ast.Expr(
                value=ast.Call(
                    func=ast.Name(id=pattern.func_name, ctx=ast.Load()),
                    args=call_args,
                    keywords=list(sample.keywords),
                )
            )
        ],
        orelse=[],
    )


def _build_inline_files_loop(pattern: _InlineWalkPattern) -> ast.For:
    loop_body: List[ast.stmt] = []
    refs = _names_referenced(pattern.middle_body, {pattern.root_name, pattern.file_name})
    if pattern.path_var:
        loop_body.append(
            ast.Assign(targets=[ast.Name(id=pattern.path_var, ctx=ast.Store())], value=_item_path_subscript())
        )
    elif refs & {pattern.root_name, pattern.file_name}:
        loop_body.append(
            ast.Assign(targets=[ast.Name(id="file_path", ctx=ast.Store())], value=_item_path_subscript())
        )
    if pattern.file_name in refs:
        loop_body.append(
            ast.Assign(
                targets=[ast.Name(id=pattern.file_name, ctx=ast.Store())],
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id="os", ctx=ast.Load()), attr="path", ctx=ast.Load()),
                        attr="basename",
                        ctx=ast.Load(),
                    ),
                    args=[_item_path_subscript()],
                    keywords=[],
                ),
            )
        )
    loop_body.append(
        ast.Assign(targets=[ast.Name(id=pattern.data_var, ctx=ast.Store())], value=_item_data_subscript())
    )
    loop_body.extend(pattern.middle_body)
    return ast.For(
        target=ast.Name(id="item", ctx=ast.Store()),
        iter=ast.Name(id="files", ctx=ast.Load()),
        body=loop_body,
        orelse=[],
    )


def _cleanup_orphan_root_assigns(tree: ast.Module) -> None:
    used: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)

    new_body: List[ast.stmt] = []
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id == "root_folder"
        ):
            var = stmt.targets[0].id
            if var not in used:
                continue
        new_body.append(stmt)
    tree.body = new_body


def _replace_stmt_at_index(body: List[ast.stmt], index: int, new_stmt: ast.stmt) -> List[ast.stmt]:
    out = list(body)
    out[index] = new_stmt
    return out


def _apply_function_transform(tree: ast.Module) -> Tuple[bool, List[str]]:
    pattern = _find_json_file_function(tree)
    if not pattern:
        return False, []
    site = _find_walk_call_site(tree, pattern)
    if not site:
        return False, []

    files_loop = _build_files_func_loop(pattern)
    if site.host_func is not None:
        site.host_func.body = _replace_stmt_at_index(site.host_func.body, site.loop_index, files_loop)
    else:
        tree.body = _replace_stmt_at_index(tree.body, site.loop_index, files_loop)

    replaced_func = False
    new_body: List[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == pattern.func_name and not replaced_func:
            new_body.append(_build_item_function(pattern))
            replaced_func = True
        else:
            new_body.append(stmt)
    if not replaced_func:
        return False, []
    tree.body = new_body
    return True, [
        f"已将 {pattern.func_name}() 从 json.load/json.dump + os.walk 转为 for item in files（修改 item['data']）"
    ]


def _apply_inline_transform(tree: ast.Module) -> Tuple[bool, List[str]]:
    pattern = _find_inline_walk_pattern(tree)
    if not pattern:
        return False, []

    files_loop = _build_inline_files_loop(pattern)
    if pattern.host_func is not None:
        pattern.host_func.body = _replace_stmt_at_index(
            pattern.host_func.body, pattern.outer_loop_index, files_loop
        )
    else:
        tree.body = _replace_stmt_at_index(tree.body, pattern.outer_loop_index, files_loop)
    return True, ["已将内联 os.walk + json.load/json.dump 转为 for item in files（修改 item['data']）"]


def _unparse_tree(tree: ast.Module) -> Optional[str]:
    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree)
    except Exception:
        return None


def transform_json_file_walk_pattern(script: str) -> Tuple[str, List[str]]:
    """识别 json.load/json.dump + os.walk 并转为 for item in files。"""
    notes: List[str] = []
    src = script or ""
    if not src.strip():
        return src, notes
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, notes
    if not isinstance(tree, ast.Module):
        return src, notes

    ok, transform_notes = _apply_function_transform(tree)
    if not ok:
        ok, transform_notes = _apply_inline_transform(tree)
    if not ok:
        return src, notes

    _cleanup_orphan_root_assigns(tree)
    result = _unparse_tree(tree)
    if result is None:
        return src, notes
    notes.extend(transform_notes)
    return result, notes


def has_json_file_walk_pattern(script: str) -> bool:
    try:
        tree = ast.parse(script or "")
    except SyntaxError:
        return False
    if not isinstance(tree, ast.Module):
        return False
    fn = _find_json_file_function(tree)
    if fn and _find_walk_call_site(tree, fn):
        return True
    return _find_inline_walk_pattern(tree) is not None
