from go_search_problem import GoProblem, GoState
import numpy as np 
import torch 
import models
BLACK = 0
WHITE = 1

class GoProblemSimpleHeuristic(GoProblem):
    def __init__(self, state=None):
        super().__init__(state=state)

    def heuristic(self, state, player_index):
        """
        Very simple heuristic that just compares the number of pieces for each player
        
        Having more pieces (>1) than the opponent means that some were captured, capturing is generally good.
        """
        return len(state.get_pieces_coordinates(BLACK)) - len(state.get_pieces_coordinates(WHITE))

    def __str__(self) -> str:
        return "Simple Heuristic"


class GoProblemLearnedHeuristic(GoProblem):
    def __init__(self, model=None, state=None):
        super().__init__(state=state)
        self.model = model
    
    def get_features(self, game_state: GoState):
        """
        Map a game state to a list of features.

        Some useful functions from game_state include:
            game_state.size: size of the board
            get_pieces_coordinates(player_index): get coordinates of all pieces of a player (0 or 1)
            get_pieces_array(player_index): get a 2D array of pieces of a player (0 or 1)
            
            get_board(): get a 2D array of the board with 4 channels (player 0, player 1, empty, and player to move). 4 channels means the array will be of size 4 x n x n
        
            Descriptions of these methods can be found in the GoState

        Input:
            game_state: GoState to encode into a fixed size list of features
        Output:
            features: list of features
        """
        board = game_state.get_board()

        features = board.flatten()
        return features.astype(np.float32)

    def encoding(self, state):
        """
        Get encoding of state (convert state to features)
        Note, this may call get_features() from Task 1. 

        Input:
            state: GoState to encode into a fixed size list of features
        Output:
            features: list of features
        """
        return self.get_features(state)

    def heuristic(self, state, player_index):
        """
        Return heuristic (value) of current state

        Input:
            state: GoState to encode into a fixed size list of features
            player_index: index of player to evaluate heuristic for
        Output:
            value: heuristic (value) of current state
        """
        features = self.encoding(state)
        features_tensor = torch.tensor(features)
        
        value = self.model(features_tensor)


        # Note, your agent may perform better if you force it not to pass
        # (i.e., don't select action #25 on a 5x5 board unless necessary)
        return value

    def __str__(self) -> str:
        return "Learned Heuristic"
