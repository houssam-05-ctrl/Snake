// The high-level screens the app can be in. SnakeGame's main loop never
// hardcodes what a screen looks like or does — it just asks the Screen
// mapped to the current GameState to tick(), render(), and handleKeyPress().
public enum GameState {
    MAIN_MENU,
    PLAYING,
    PAUSED,
    GAME_OVER,
    PROFILE,
    STATISTICS
}
