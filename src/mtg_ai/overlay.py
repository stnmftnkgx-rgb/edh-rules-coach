from __future__ import annotations

import tkinter as tk
from pathlib import Path

from .card_db import CardDatabase
from .coach import Coach, load_state, recommendations_as_text
from .forge_prior import ForgePriorModel, ForgePriorPolicy
from .learned_policy import LearnedPolicy, LinearPolicyModel


class CoachOverlay:
    def __init__(
        self,
        state_path: str | Path,
        model_path: str | Path | None = None,
        forge_prior_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        policy = None
        if forge_prior_path:
            db = CardDatabase.load(db_path) if db_path else None
            policy = ForgePriorPolicy(ForgePriorModel.load(forge_prior_path), db=db)
        elif model_path:
            policy = LearnedPolicy(LinearPolicyModel.load(model_path))
        self.coach = Coach(policy=policy)
        self.root = tk.Tk()
        self.root.title("MTG EDH AI Coach")
        self.root.attributes("-topmost", True)
        self.root.geometry("520x360+80+80")
        self.root.configure(bg="#111111")

        self.text = tk.Text(
            self.root,
            wrap="word",
            bg="#111111",
            fg="#f5f0df",
            insertbackground="#f5f0df",
            font=("Microsoft YaHei UI", 11),
            relief="flat",
        )
        self.text.pack(fill="both", expand=True, padx=12, pady=12)

        button_frame = tk.Frame(self.root, bg="#111111")
        button_frame.pack(fill="x", padx=12, pady=(0, 12))
        tk.Button(button_frame, text="刷新建议", command=self.refresh).pack(side="left")
        tk.Button(button_frame, text="最小化", command=self.root.iconify).pack(side="left", padx=8)
        tk.Button(button_frame, text="关闭", command=self.root.destroy).pack(side="right")

        self.refresh()

    def refresh(self) -> None:
        self.text.delete("1.0", "end")
        try:
            state = load_state(self.state_path)
            recommendations = self.coach.recommend(state, top_k=3)
            body = recommendations_as_text(recommendations)
        except Exception as exc:
            body = f"读取局面失败：{exc}"
        self.text.insert("1.0", body)

    def run(self) -> None:
        self.root.mainloop()


def run_overlay(
    state_path: str | Path,
    model_path: str | Path | None = None,
    forge_prior_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> None:
    CoachOverlay(
        state_path,
        model_path=model_path,
        forge_prior_path=forge_prior_path,
        db_path=db_path,
    ).run()
