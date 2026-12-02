"""Launch with python -m chessforge.interface."""

import base64
import logging
from functools import partial
from pathlib import Path

import gradio as gr

from chessforge.interface import RELEASES
from chessforge.interface.game import (
    DEFAULT_PROFILE,
    TITLE_CHOICES,
    Game,
    PlayerProfile,
    render_board,
    render_scoresheet,
)

ASSETS = Path(__file__).parent
LOG = logging.getLogger(__name__)


def header():
    knight = base64.b64encode((ASSETS / "knight.png").read_bytes()).decode("ascii")
    return f"""
    <header class="masthead"><b>ChessForge</b>
        <a href="https://huggingface.co/chessforge" target="_blank" rel="noopener">
            Model cards <span aria-hidden="true">↗</span></a></header>
    <div class="intro"><div><h1>Play ChessForge</h1>
        <p>Select a piece, then its destination.</p></div>
        <img src="data:image/png;base64,{knight}" alt="" width="113" height="132"></div>
    """


def view(game, error=False):
    return (
        game,
        render_board(game, error=error),
        render_scoresheet(game.board),
        gr.Button(visible=error),
    )


def model_turn(game, *, predict_move):
    if game.board.turn != game.player and not game.board.is_game_over():
        yield view(game)
        try:
            move = predict_move(
                game.board, game.model, game.opponent_profile, game.player_profile
            )
            game.board.push(move)
        except Exception:
            LOG.exception("ChessForge %s failed to reply", game.model)
            yield view(game, error=True)
            return
    yield view(game)


def profile_inputs(label):
    with gr.Row(elem_classes="profile-fields"):
        elo = gr.Number(
            value=DEFAULT_PROFILE.elo,
            label=f"{label} Elo",
            precision=0,
            minimum=0,
            maximum=32767,  # Ratings are stored as signed 16-bit integers.
            min_width=92,
        )
        title = gr.Dropdown(
            TITLE_CHOICES,
            value=DEFAULT_PROFILE.title,
            label=f"{label} title",
            filterable=False,
            min_width=108,
        )
    return elo, title


def build_app(predict_move=None):
    if predict_move is None:
        from chessforge.interface.opponent import choose_move

        predict_move = choose_move
    reply = partial(model_turn, predict_move=predict_move)
    initial = Game()
    with gr.Blocks(title="Play ChessForge", analytics_enabled=False) as app:
        session = gr.State(initial)
        gr.HTML(header(), apply_default_css=False)
        with gr.Row(elem_id="game-layout"):
            with gr.Column(scale=3, min_width=280):
                board = gr.HTML(
                    render_board(initial),
                    js_on_load=(ASSETS / "board.js").read_text(),
                    apply_default_css=False,
                )
                retry = gr.Button("Retry model move", visible=False)
            with gr.Column(scale=2, min_width=240, elem_id="game-sidebar"):
                gr.HTML(
                    '<h2 class="setup-title">Game setup</h2>', apply_default_css=False
                )
                model = gr.Radio(
                    list(RELEASES),
                    value="5M",
                    label="Opponent model",
                    elem_id="model-choice",
                )
                side = gr.Radio(
                    ["White", "Black"],
                    value="White",
                    label="Your pieces",
                    elem_id="side-choice",
                )
                player_elo, player_title = profile_inputs("Your")
                opponent_elo, opponent_title = profile_inputs("Opponent")
                gr.HTML(
                    '<p class="profile-note">Elo and title changes apply to the next game.</p>',
                    apply_default_css=False,
                )
                start = gr.Button(
                    "Start new game", elem_id="new-game", variant="primary"
                )
                scores = gr.HTML(
                    render_scoresheet(initial.board),
                    apply_default_css=False,
                    js_on_load="""watch("value", () => {
                        const list = element.querySelector(".score-scroll");
                        if (list) list.scrollTop = list.scrollHeight;
                    });""",
                )

        def new_game(size, color, your_elo, your_title, model_elo, model_title):
            if None in (your_elo, your_title, model_elo, model_title):
                raise gr.Error("Enter an Elo rating and choose a title for both sides.")
            yield from reply(
                Game(
                    model=size,
                    player=color == "White",
                    player_profile=PlayerProfile(your_elo, your_title),
                    opponent_profile=PlayerProfile(model_elo, model_title),
                )
            )

        def player_move(game, event: gr.EventData):
            try:
                game.play(event.uci, event.position)
            except ValueError as exc:
                gr.Warning(str(exc))
                yield view(
                    game,
                    error=game.board.turn != game.player
                    and not game.board.is_game_over(),
                )
                return
            yield from reply(game)

        outputs = [session, board, scores, retry]
        # Serialize board updates and checkpoint loads across all three actions.
        options = dict(
            outputs=outputs,
            concurrency_id="chess",
            concurrency_limit=1,
            show_progress="hidden",
        )
        board.move_piece(player_move, inputs=session, **options)
        start.click(
            new_game,
            inputs=[
                model,
                side,
                player_elo,
                player_title,
                opponent_elo,
                opponent_title,
            ],
            **options,
        )
        retry.click(reply, inputs=session, **options)
    return app


def main(predict_move=None):
    build_app(predict_move).launch(
        css_paths=ASSETS / "style.css",
        footer_links=[],
        theme=gr.themes.Base(font=["Helvetica Neue", "Arial", "sans-serif"]),
    )


if __name__ == "__main__":
    main()
