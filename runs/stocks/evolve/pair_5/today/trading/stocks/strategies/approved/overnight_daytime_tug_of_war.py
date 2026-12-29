import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    opn = bars["open"]

    overnight = opn / close.shift(1) - 1.0
    daytime = close / opn - 1.0

    # A "tug of war" day: bought overnight, sold back during the session.
    tug = ((overnight > 0) & (daytime < 0)).astype(float)
    tug = tug.where(overnight.notna() & daytime.notna())

    # How often it happened this month, compared with this stock's own past year.
    recent = tug.rolling(21, min_periods=21).mean()
    usual = recent.rolling(252, min_periods=126).mean()
    spread = recent.rolling(252, min_periods=126).std()
    z = ((recent - usual) / spread.replace(0.0, np.nan)).clip(-2.0, 2.0)

    # Partly invested by default, tilted by how unusual the tug of war is.
    tilt = (0.6 + 0.35 * z).clip(0.0, 1.0)

    # Mild risk cap so that very wild names do not dominate the account.
    vol = close.pct_change().rolling(63, min_periods=42).std() * np.sqrt(252.0)
    size = (0.30 / vol.replace(0.0, np.nan)).clip(upper=1.0)

    # Smooth and step the position to keep trading costs low.
    position = (tilt * size).rolling(5, min_periods=1).mean()
    position = (position * 5.0).round() / 5.0

    return position.fillna(0.0).clip(0.0, 1.0)
