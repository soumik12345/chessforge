"""Launch with python -m chessforge.interface."""

import base64
import logging
from functools import partial
from pathlib import Path

import gradio as gr

from chessforge.interface import RELEASES
from chessforge.interface.game import (
    DEFAULT_PROFILE,
    MAX_SUGGESTIONS,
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


def view(game, error=False, analyzing=False):
    return (
        game,
        render_board(game, error=error, analyzing=analyzing),
        render_scoresheet(game.board),
        gr.Button(
            "Retry suggestions" if game.analysis else "Retry model move", visible=error
        ),
    )


def model_turn(game, *, predict_move, recommend_moves=None):
    if game.board.is_game_over():
        yield view(game)
        return
    if game.analysis and not game.suggestions:
        yield view(game, analyzing=True)
        try:
            if recommend_moves is None:
                from chessforge.interface.opponent import recommend_moves

            turn = game.board.turn
            game.suggestions = recommend_moves(
                game.board,
                game.model,
                game.profile_for(turn),
                game.profile_for(not turn),
                MAX_SUGGESTIONS,
            )
        except Exception:
            LOG.exception("ChessForge %s failed to analyze", game.model)
            yield view(game, error=True)
            return
    elif not game.analysis and game.board.turn != game.player:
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


def build_app(predict_move=None, recommend_moves=None):
    if predict_move is None:
        from chessforge.interface.opponent import choose_move

        predict_move = choose_move
    reply = partial(
        model_turn, predict_move=predict_move, recommend_moves=recommend_moves
    )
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
                analysis = gr.Checkbox(
                    label="Analysis mode", value=False, elem_id="analysis-mode"
                )
                model = gr.Radio(
                    list(RELEASES),
                    value="5M",
                    label="Opponent model",
                    elem_id="model-choice",
                )
                top_k = gr.Radio(
                    list(range(1, MAX_SUGGESTIONS + 1)),
                    value=initial.top_k,
                    label="Suggested moves",
                    visible=False,
                    elem_id="suggestion-count",
                )
                side = gr.Radio(
                    ["White", "Black"],
                    value="White",
                    label="Your pieces",
                    elem_id="side-choice",
                )
                player_elo, player_title = profile_inputs("Your")
                opponent_elo, opponent_title = profile_inputs("Opponent")
                profile_note = gr.HTML(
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

        def new_game(
            size, color, your_elo, your_title, model_elo, model_title, enabled, count
        ):
            if None in (your_elo, your_title, model_elo, model_title):
                raise gr.Error("Enter an Elo rating and choose a title for both sides.")
            yield from reply(
                Game(
                    model=size,
                    player=color == "White",
                    player_profile=PlayerProfile(your_elo, your_title),
                    opponent_profile=PlayerProfile(model_elo, model_title),
                    analysis=enabled,
                    top_k=count,
                )
            )

        def player_move(game, event: gr.EventData):
            try:
                game.play(event.uci, event.position)
            except ValueError as exc:
                gr.Warning(str(exc))
                yield view(
                    game,
                    error=not game.analysis
                    and game.board.turn != game.player
                    and not game.board.is_game_over(),
                )
                return
            yield from reply(game)

        def analysis_controls(enabled):
            first, second = (
                ("Player 1", "Player 2") if enabled else ("Your", "Opponent")
            )
            note = (
                "Both players move on this board. Arrows show the model’s most likely moves."
                if enabled
                else "Elo and title changes apply to the next game."
            )
            return (
                gr.update(label="Analysis model" if enabled else "Opponent model"),
                gr.update(label=f"{first} pieces"),
                gr.update(label=f"{first} Elo"),
                gr.update(label=f"{first} title"),
                gr.update(label=f"{second} Elo"),
                gr.update(label=f"{second} title"),
                gr.update(visible=enabled),
                f'<p class="profile-note">{note}</p>',
            )

        def update_analysis(
            game,
            size,
            color,
            your_elo,
            your_title,
            model_elo,
            model_title,
            enabled,
            count,
        ):
            if not enabled and not game.analysis:
                yield (gr.skip(),) * 4
                return
            if enabled:
                # A cleared rating can be transient while editing. Keep the active value
                # until the player finishes entering a replacement.
                first = PlayerProfile(
                    your_elo if your_elo is not None else game.player_profile.elo,
                    your_title or game.player_profile.title,
                )
                second = PlayerProfile(
                    model_elo if model_elo is not None else game.opponent_profile.elo,
                    model_title or game.opponent_profile.title,
                )
                settings = (size, color == "White", first, second)
                if settings != (
                    game.model,
                    game.player,
                    game.player_profile,
                    game.opponent_profile,
                ):
                    game.suggestions.clear()
                    (
                        game.model,
                        game.player,
                        game.player_profile,
                        game.opponent_profile,
                    ) = settings
                game.top_k = count
            else:
                game.suggestions.clear()
            game.analysis = enabled
            yield from reply(game)

        outputs = [session, board, scores, retry]
        # Serialize board updates and checkpoint loads across game actions.
        options = dict(
            outputs=outputs,
            concurrency_id="chess",
            concurrency_limit=1,
            show_progress="hidden",
        )
        board.move_piece(player_move, inputs=session, **options)
        settings = [model, side, player_elo, player_title, opponent_elo, opponent_title]
        setup_inputs = [*settings, analysis, top_k]
        start.click(new_game, inputs=setup_inputs, **options)
        analysis.input(
            analysis_controls,
            inputs=analysis,
            outputs=[*settings, top_k, profile_note],
            queue=False,
            show_progress="hidden",
        )
        gr.on(
            triggers=[
                analysis.input,
                model.input,
                side.input,
                player_elo.blur,
                player_title.input,
                opponent_elo.blur,
                opponent_title.input,
                top_k.input,
            ],
            fn=update_analysis,
            inputs=[session, *setup_inputs],
            trigger_mode="always_last",
            **options,
        )
        retry.click(reply, inputs=session, **options)
    return app


def main(predict_move=None, recommend_moves=None):
    build_app(predict_move, recommend_moves).launch(
        css_paths=ASSETS / "style.css",
        footer_links=[],
        theme=gr.themes.Base(font=["Helvetica Neue", "Arial", "sans-serif"]),
    )


if __name__ == "__main__":
    main()
