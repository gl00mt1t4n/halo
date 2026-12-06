import re
import tempfile
from pathlib import Path

import pytest

from hexorcist import toolchain
from hexorcist.asm import (
    Mutation,
    PatchError,
    apply_patch,
    canon,
    changed_lines,
    clean,
    instructions,
    mutate,
    mutations,
    similarity,
)

C = """
static const char *msg = "a # b";
int func0(int n) { int s = 0; for (int i = 0; i < n; i++) s += i * 3 + msg[0]; return s; }
int main(void) { return func0(5) != 30 + 5 * 97; }
"""

LISTING = """\t.text
\t.globl\tfunc0
func0:
\tpushq\t%rbp
\tmovq\t%rsp, %rbp
\tsubq\t$16, %rsp
\tcmpl\t$5, %edi
\tjle\t.L2
\taddl\t$3, %eax
\tsall\t%eax
\tcmpl\t%esi, %edi
\tmovl\t8(%rdi,%rcx,4), %eax
\txorl\t%eax, %eax
\tsetg\t%al
.L2:
\tleave
\tret
"""


def build_and_run(listing: str) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        assert toolchain.assemble(cwd, "x", listing).ok
        assert toolchain.link(cwd, ["x.o"], "x").ok
        return toolchain.run(cwd / "x", 2, isolate=False).status or 0


def test_clean_assembles_and_behaves_like_the_original():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        (cwd / "x.c").write_text(C)
        assert toolchain.compile_c(cwd, "x", "O0").ok
        raw = (cwd / "x.s").read_text()
    listing = clean(raw)
    assert ".cfi" not in listing
    assert ".ident" not in listing
    assert ".LFB" not in raw or ".LFB" not in listing
    assert '"a # b"' in listing
    assert build_and_run(listing) == 0
    assert build_and_run(listing.replace("$515", "$516")) == 1


def test_clean_drops_only_unreferenced_local_labels():
    listing = clean('.LFB0:\nfunc0:\n.L3:\n\tjmp\t.L3\n.L4:\n\t.cfi_startproc\n\t.file\t"x.c"\n# comment\n\n\tret\n')
    assert listing == "func0:\n.L3:\n\tjmp\t.L3\n\tret\n"


def test_canon_strips_comments_outside_strings_and_spaces():
    assert canon("\tmovl\t%eax ,  %ebx  # note") == "movl %eax,%ebx"
    assert canon('\t.string\t"a #  b"  # c') == '.string "a #  b"'


def test_patch_replace_insert_delete():
    patched = apply_patch(
        LISTING, "@@ 8\n-\tjle .L2\n+\tjl\t.L2\n@@ 13\n \txorl %eax,%eax\n+\tnop\n@@ 14\n-\tsetg %al\n"
    )
    lines = patched.splitlines()
    assert lines[7] == "\tjl\t.L2"
    assert lines[12:15] == ["\txorl\t%eax, %eax", "\tnop", ".L2:"]
    assert changed_lines(LISTING, patched) == 2


def test_patch_accepts_unified_headers_and_line_number_prefixes():
    patch = "--- a.s\n+++ b.s\n@@ -8,1 +8,1 @@\n-   8\tjle\t.L2\n+   8\tjl\t.L2\n"
    assert apply_patch(LISTING, patch).splitlines()[7] == "\tjl\t.L2"


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ("-\tjle .L2\n", "before the first @@"),
        ("nothing here", "before the first @@"),
        ("", "no hunks"),
        ("@@ 99\n-\tret\n", "out of range"),
        ("@@ 8\n-\tjl .L2\n", "line 8 is 'jle\\t.L2', not 'jl .L2'"),
        ("@@ 8\n-\tjle .L2\n@@ 8\n-\tjle .L2\n", "overlaps"),
        ("@@ 9\n \taddl $3,%eax\n@@ 7\n \tcmpl $5,%edi\n", "overlaps or precedes"),
        ("@@ 8\n+\t.globl\tstrcmp\n", "directive"),
        ("@@ 8\n+strcmp:\n", "not local"),
        ("@@ 8\n+.L9: .globl strcmp\n", "directive"),
        ("@@ 8\n+\tnop; .globl x\n", "more than one statement"),
    ],
)
def test_patch_rejections(patch, message):
    with pytest.raises(PatchError, match=re.escape(message)):
        apply_patch(LISTING, patch)


def test_patch_accepts_tab_led_context_lines():
    patched = apply_patch(LISTING, "@@ 7\n\tcmpl\t$5, %edi\n-\tjle .L2\n+\tjl\t.L2\n")
    assert patched.splitlines()[6:8] == ["\tcmpl\t$5, %edi", "\tjl\t.L2"]


def test_patch_accepts_added_local_labels():
    assert ".L9:" in apply_patch(LISTING, "@@ 8\n+.L9:\n")


def test_changed_lines_counts_replace_insert_delete():
    assert changed_lines("a\nb\nc\n", "a\nx\ny\nc\n") == 2
    assert changed_lines("a\nb\nc\n", "a\nc\n") == 1
    assert changed_lines("a\nb\n", "a\n  b\n") == 0


def by_operator(found: list[Mutation]) -> dict[str, list[tuple[int, str | None]]]:
    out: dict[str, list[tuple[int, str | None]]] = {}
    for m in found:
        out.setdefault(m.operator, []).append((m.line, m.after))
    return out


def test_mutation_operators():
    ops = by_operator(mutations(LISTING))
    assert ops["negate"] == [(8, "\tjg\t.L2"), (14, "\tsetle\t%al")]
    assert ops["boundary"] == [(8, "\tjl\t.L2"), (14, "\tsetge\t%al")]
    assert ops["signedness"] == [(8, "\tjbe\t.L2"), (14, "\tseta\t%al")]
    assert ops["immediate"] == [
        (7, "\tcmpl\t$6, %edi"),
        (7, "\tcmpl\t$4, %edi"),
        (9, "\taddl\t$4, %eax"),
        (9, "\taddl\t$2, %eax"),
    ]
    assert ops["arith"] == [(9, "\tsubl\t$3, %eax"), (10, "\tshrl\t%eax")]
    assert ops["swap"] == [(11, "\tcmpl\t%edi, %esi")]
    assert ops["offset"] == [(12, "\tmovl\t12(%rdi,%rcx,4), %eax"), (12, "\tmovl\t4(%rdi,%rcx,4), %eax")]
    assert ops["drop"] == [(9, None), (10, None)]


def test_mutations_never_touch_frame_lines():
    touched = {m.line for m in mutations(LISTING)}
    assert not touched & {1, 2, 3, 4, 5, 6, 13, 15, 16, 17}


def test_mutate_replaces_or_deletes():
    m = Mutation(operator="drop", line=9, before="\taddl\t$3, %eax", after=None)
    assert "addl" not in mutate(LISTING, m)
    assert len(mutate(LISTING, m).splitlines()) == len(LISTING.splitlines()) - 1


def test_similarity_ignores_label_numbering():
    renamed = LISTING.replace(".L2", ".L7")
    assert instructions(renamed) == instructions(LISTING)
    assert similarity(renamed, LISTING) == 1.0
    assert similarity(LISTING.replace("jle", "jg"), LISTING) < 1.0
