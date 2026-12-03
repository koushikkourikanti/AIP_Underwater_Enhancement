
import streamlit as st


def apply_premium_styles():
    st.markdown(
        """
        <style>

        /* PREMIUM OCEAN BACKGROUND */

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(
                    circle at 80% 10%,
                    rgba(21, 191, 196, 0.14),
                    transparent 38%
                ),
                radial-gradient(
                    circle at 10% 85%,
                    rgba(111, 79, 231, 0.13),
                    transparent 42%
                ),
                linear-gradient(
                    135deg,
                    #030914 0%,
                    #071727 48%,
                    #091e31 100%
                ) !important;

            color: #eefcff;
        }

        /* ANIMATED OCEAN AMBIENCE */

        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;

            width: 480px;
            height: 480px;

            top: -180px;
            right: -150px;

            border-radius: 50%;

            background: radial-gradient(
                circle,
                rgba(39, 235, 218, 0.12),
                transparent 65%
            );

            filter: blur(35px);
            pointer-events: none;

            animation: oceanFloat 18s
                ease-in-out infinite alternate;
        }

        @keyframes oceanFloat {
            0% {
                transform: translate(0, 0)
                    scale(1);
            }

            100% {
                transform: translate(-110px, 125px)
                    scale(1.25);
            }
        }

        /* PREMIUM SIDEBAR */

        [data-testid="stSidebar"] {
            background: linear-gradient(
                180deg,
                #061320 0%,
                #092334 100%
            ) !important;

            border-right: 1px solid
                rgba(94, 233, 223, 0.24);
        }

        /* SOFT CONTENT REVEAL */

        .main .block-container {
            animation: premiumEntrance 0.7s ease-out;
            max-width: 1550px;
        }

        @keyframes premiumEntrance {
            from {
                opacity: 0;
                transform: translateY(14px);
            }

            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        /* TYPOGRAPHY */

        h1, h2, h3 {
            color: #efffff !important;
            letter-spacing: -0.035em;
        }

        h1 {
            text-shadow: 0 0 30px
                rgba(56, 214, 207, 0.12);
        }

        /* GLASS METRIC CARDS */

        [data-testid="stMetric"] {
            background: linear-gradient(
                140deg,
                rgba(16, 51, 69, 0.86),
                rgba(8, 29, 44, 0.78)
            );

            backdrop-filter: blur(18px);

            border: 1px solid
                rgba(110, 237, 225, 0.22);

            border-radius: 20px;

            padding: 19px;

            box-shadow:
                0 16px 40px rgba(0, 0, 0, 0.18);

            transition:
                transform 0.35s ease,
                border-color 0.35s ease,
                box-shadow 0.35s ease;
        }

        [data-testid="stMetric"]:hover {
            transform: translateY(-4px);

            border-color:
                rgba(110, 237, 225, 0.55);

            box-shadow:
                0 20px 48px rgba(0, 0, 0, 0.30);
        }

        [data-testid="stMetricValue"] {
            color: #75f1e1 !important;
        }

        /* PREMIUM BUTTONS */

        div[data-testid="stButton"] button {
            border-radius: 13px;

            background: linear-gradient(
                120deg,
                rgba(14, 79, 96, 0.92),
                rgba(13, 48, 78, 0.92)
            );

            border: 1px solid
                rgba(115, 238, 230, 0.38);

            color: #ecffff;

            transition:
                transform 0.25s ease,
                box-shadow 0.25s ease,
                border-color 0.25s ease;
        }

        div[data-testid="stButton"] button:hover {
            transform: translateY(-2px);

            border-color: #62eadb;

            box-shadow:
                0 10px 28px rgba(34, 218, 200, 0.18);
        }

        /* IMAGE PRESENTATION */

        [data-testid="stImage"] img {
            border-radius: 16px;

            border: 1px solid
                rgba(114, 233, 225, 0.23);

            transition:
                box-shadow 0.35s ease;
        }

        [data-testid="stImage"] img:hover {
            box-shadow:
                0 12px 32px rgba(0, 0, 0, 0.24);
        }

        /* SCIENTIFIC CHART PANELS */

        [data-testid="stPlotlyChart"] {
            border-radius: 19px;

            border: 1px solid
                rgba(97, 225, 218, 0.22);

            background: rgba(
                7, 25, 40, 0.55
            );

            padding: 10px;
        }

        /* HORIZONTAL DIVIDERS */

        hr {
            border-color:
                rgba(109, 232, 222, 0.15) !important;
        }

        /* ACCESSIBILITY */

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }
        }

        </style>
        """,
        unsafe_allow_html=True
    )
