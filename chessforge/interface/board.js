// Gradio supplies element, trigger and watch to this component.
let selected;
let returnFocus = false;
const squareAt = (name) => element.querySelector(`[data-square="${name}"]`);
const squares = () => [...element.querySelectorAll("[data-square]")];

function clearSelection() {
    for (const square of squares()) square.classList.remove("selected", "legal");
    const promotion = element.querySelector(".promotion");
    promotion.hidden = true;
    promotion.replaceChildren();
    selected = null;
}

function focusSquare(square) {
    for (const cell of squares()) cell.tabIndex = -1;
    square.tabIndex = 0;
    square.focus({preventScroll: true});
}

function submitMove(uci) {
    const position = element.querySelector(".position").dataset.position;
    returnFocus = true;
    clearSelection();
    for (const square of squares()) square.disabled = true;
    trigger("move_piece", {uci, position});
}

function choosePromotion(from, moves) {
    const picker = element.querySelector(".promotion");
    picker.hidden = false;
    picker.replaceChildren();
    const title = document.createElement("strong");
    title.textContent = "Promote to";
    picker.append(title);
    for (const move of moves) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = {q: "Queen", r: "Rook", b: "Bishop", n: "Knight"}[move[2]];
        button.onclick = () => submitMove(from + move);
        picker.append(button);
    }
    picker.querySelector("button").focus();
}

element.addEventListener("click", (event) => {
    const square = event.target.closest("[data-square]");
    if (!square || square.disabled) return;
    const name = square.dataset.square;
    if (selected) {
        const moves = selected.dataset.moves.split(" ").filter(m => m.slice(0, 2) === name);
        if (moves.length > 1) return choosePromotion(selected.dataset.square, moves);
        if (moves.length === 1) return submitMove(selected.dataset.square + moves[0]);
    }
    const previous = selected;
    clearSelection();
    focusSquare(square);
    if (square === previous || !square.dataset.moves) return;
    selected = square;
    square.classList.add("selected");
    for (const move of square.dataset.moves.split(" ")) {
        squareAt(move.slice(0, 2)).classList.add("legal");
    }
});

element.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && selected) {
        focusSquare(selected);
        clearSelection();
        return;
    }
    const offset = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8}[event.key];
    const cells = squares();
    const index = cells.indexOf(event.target);
    if (!offset || index < 0) return;
    event.preventDefault();
    if ((offset === 1 && index % 8 === 7) || (offset === -1 && index % 8 === 0)) return;
    if (cells[index + offset]) focusSquare(cells[index + offset]);
});

watch("value", () => {
    selected = null;
    const first = element.querySelector('[data-square][tabindex="0"]');
    if (returnFocus && first) {
        returnFocus = false;
        if (document.activeElement === document.body || element.contains(document.activeElement)) {
            first.focus({preventScroll: true});
        }
    }
});
