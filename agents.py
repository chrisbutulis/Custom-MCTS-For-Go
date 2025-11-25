import math
from typing import Dict, Tuple
from go_search_problem import GoProblem, GoState, Action
from adversarial_search_problem import GameState
from heuristic_go_problems import *
import random
from abc import ABC, abstractmethod
import numpy as np
import time
from game_runner import run_many
from torch import nn
from models import ValueNetwork, load_model
import matplotlib.pyplot as plt
import pickle

MAXIMIZER = 0
MIMIZER = 1
CUSHION = 0.4
CAPTURE_THRESHOLD = 4
OPENING_BOOK_THRESHOLD = 3
TIME_LIMIT_CURVE_CONST = -2
EPSILON = 0.7

class GameAgent():
    # Interface for Game agents
    @abstractmethod
    def get_move(self, game_state: GameState, time_limit: float) -> Action:
        # Given a state and time limit, return an action
        pass


class RandomAgent(GameAgent):
    # An Agent that makes random moves

    def __init__(self):
        self.search_problem = GoProblem()

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get random move for a given state
        """
        actions = self.search_problem.get_available_actions(game_state)
        return random.choice(actions)

    def __str__(self):
        return "RandomAgent"


class GreedyAgent(GameAgent):
    def __init__(self, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get move of agent for given game state.
        Greedy agent looks one step ahead with the provided heuristic and chooses the best available action
        (Greedy agent does not consider remaining time)

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        """
        # Create new GoSearchProblem with provided heuristic
        search_problem = self.search_problem

        # Player 0 is maximizing
        if game_state.player_to_move() == MAXIMIZER:
            best_value = -float('inf')
        else:
            best_value = float('inf')
        best_action = None

        # Get Available actions
        actions = search_problem.get_available_actions(game_state)
        random.shuffle(actions)
        # Compare heuristic of every reachable next state
        for action in actions:
            new_state = search_problem.transition(game_state, action)
            value = search_problem.heuristic(new_state, new_state.player_to_move())
            if game_state.player_to_move() == MAXIMIZER:
                if value > best_value:
                    best_value = value
                    best_action = action
            else:
                if value < best_value:
                    best_value = value
                    best_action = action

        # Return best available action
        return best_action

    def __str__(self):
        """
        Description of agent (Greedy + heuristic/search problem used)
        """
        return "GreedyAgent + " + str(self.search_problem)


class MinimaxAgent(GameAgent):
    def __init__(self, depth_cutoff=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using minimax algorithm

        MiniMaxAgents should not consider time limit, they simply search to their specified depth_cutoff
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        best_action = game_state.size**2

        # check if the start is terminal, if so return None
        start_state = game_state
        if self.search_problem.is_terminal_state(start_state):
            return game_state.size**2

        actions = self.search_problem.get_available_actions(start_state)
        player = start_state.player_to_move()

        # check if the minimizer or maximizer is starting
        if player == 0:
            best_v = -float(1) # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.minimax_helper(new_state, 1, self.depth)
                # maximize best_v
                if v > best_v:
                    best_v = v
                    best_action = action
            return best_action
        else:
            best_v = float(1) # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.minimax_helper(new_state, 1, self.depth)
                # minimize best_v
                if v < best_v:
                    best_v = v
                    best_action = action
            return best_action
    
    def minimax_helper(self, state: GameState, current_depth : int, cutoff_depth: float) -> int:
        """
        Recursive helper for minimax, because minimax signature returns an action, but the algorithm as outlined in the notes returns 
        an integer 

        Input: 
            asp - the search problem 
            state - the current state 
            current_depth - the current depth in the tree 
            stats - the stats of the game that we progressively update 
            cutoff_depth - the depth at which we simply cutoff and return the heuristic (to not keep on waiting forever lol)

        Output: 
            best value found 
            the stats dictionary 
        """
        # return if terminal
        if self.search_problem.is_terminal_state(state):
            return self.search_problem.get_result(state)
        # recursion cutoff (so we don't go to infinite depth), for which we
        # estimate the value according to a heuristic
        if current_depth == cutoff_depth:
            return self.search_problem.heuristic(state, state.player_to_move())
        
        player = state.player_to_move()
        actions = self.search_problem.get_available_actions(state)
        
        # check if the minimizer or maximizer is starting
        if player == 0:
            v = -float(1)
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.minimax_helper(new_state, current_depth + 1, cutoff_depth)
                v = max(new_v, v) # maximizer!
            return v
        else:
            v = float(1)
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.minimax_helper(new_state, current_depth + 1, cutoff_depth)
                v = min(new_v, v) # minimizer!
            return v

    def __str__(self):
        return f"MinimaxAgent w/ depth {self.depth} + " + str(self.search_problem)


class AlphaBetaAgent(GameAgent):
    def __init__(self, depth_cutoff=3, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using alpha-beta algorithm

        AlphaBetaAgents should not consider time limit, they simply search to their specified depth_cutoff
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        best_action = game_state.size**2

        # check if the start is terminal, if so return None
        start_state = game_state
        if self.search_problem.is_terminal_state(start_state):
            return game_state.size**2

        actions = self.search_problem.get_available_actions(start_state)
        player = start_state.player_to_move()

        alpha = -float('inf') # best known max
        beta = float('inf') # best known min
        random.shuffle(actions)

        # check if the minimizer or maximizer is starting
        if player == 0:
            best_v = -float(1) # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.alpha_beta_helper(new_state, 1, alpha, beta, self.depth)
                # maximize best_v
                if v > best_v:
                    best_v = v
                    best_action = action
                alpha = max(alpha, best_v) # update max for pruning
            return best_action
        else:
            best_v = float(1) # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.alpha_beta_helper(new_state, 1, alpha, beta, self.depth)
                # minimize best_v
                if v < best_v:
                    best_v = v
                    best_action = action
                beta = min(beta, best_v) # update min for pruning
            return best_action
    
    def get_move_timed(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using alpha-beta algorithm

        AlphaBetaAgents should not consider time limit, they simply search to their specified depth_cutoff
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        best_action = game_state.size**2
        start_time = time.time()

        # check if the start is terminal, if so return None
        start_state = game_state
        if self.search_problem.is_terminal_state(start_state):
            return game_state.size**2

        actions = self.search_problem.get_available_actions(start_state)
        player = start_state.player_to_move()

        alpha = -float('inf') # best known max
        beta = float('inf') # best known min
        random.shuffle(actions)

        # check if the minimizer or maximizer is starting
        if player == 0:
            best_v = -float('inf') # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.alpha_beta_helper_timed(new_state, 1, alpha, beta, self.depth, start_time, time_limit)
                # maximize best_v
                if v > best_v:
                    best_v = v
                    best_action = action
                alpha = max(alpha, best_v) # update max for pruning
            return best_action
        else:
            best_v = float('inf') # worst case val
            for action in actions:
                new_state = self.search_problem.transition(start_state, action)
                v = self.alpha_beta_helper_timed(new_state, 1, alpha, beta, self.depth, start_time, time_limit)
                # minimize best_v
                if v < best_v:
                    best_v = v
                    best_action = action
                beta = min(beta, best_v) # update min for pruning
            return best_action

    def alpha_beta_helper(self, state: GameState, current_depth : int, alpha: float, beta: float, cutoff_depth: float) -> int:
        """
        Recursive helper for alpha beta, because alpha beta signature returns an action, but the algorithm as outlined in the notes returns 
        an integer 

        Input: 
            asp - the search problem 
            state - the current state 
            current_depth - the current depth in the tree 
            stats - the stats of the game that we progressively update 
            cutoff_depth - the depth at which we simply cutoff and return the heuristic (to not keep on waiting forever lol)

        Output: 
            best value found 
            the stats dictionary 
        """
        # return if terminal
        if self.search_problem.is_terminal_state(state):
            return self.search_problem.get_result(state)
        # recursion cutoff (so we don't go to infinite depth), for which we
        # estimate the value according to a heuristic
        if current_depth > cutoff_depth:
            return self.search_problem.heuristic(state, state.player_to_move())
        player = state.player_to_move()
        actions = self.search_problem.get_available_actions(state)
        random.shuffle(actions)
        # check if the minimizer or maximizer is starting
        if player == 0:
            v = -float(1)
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.alpha_beta_helper(new_state, current_depth + 1, alpha, beta, cutoff_depth)
                v = max(new_v, v) # maximizer!
                if v >= beta: # if value is greater than the min then prune
                    return v
                alpha = max(alpha, v)
            return v
        else:
            v = float(1)
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.alpha_beta_helper(new_state, current_depth + 1, alpha, beta, cutoff_depth)
                v = min(new_v, v) # minimizer!
                if v <= alpha: # if value is less than the max, then prune
                    return v
                beta = min(beta, v)
            return v
    
    def alpha_beta_helper_timed(self, state: GameState, current_depth : int, alpha: float, beta: float, cutoff_depth: float, start_time: float, time_limit: float) -> int:
        """
        Recursive helper for alpha beta, because alpha beta signature returns an action, but the algorithm as outlined in the notes returns 
        an integer 

        Input: 
            asp - the search problem 
            state - the current state 
            current_depth - the current depth in the tree 
            stats - the stats of the game that we progressively update 
            cutoff_depth - the depth at which we simply cutoff and return the heuristic (to not keep on waiting forever lol)

        Output: 
            best value found 
            the stats dictionary 
        """
        if time.time() - start_time > time_limit:
            raise TimeoutError()
        player = state.player_to_move()
        # return if terminals
        if self.search_problem.is_terminal_state(state):
            return self.search_problem.get_result(state)
        # recursion cutoff (so we don't go to infinite depth), for which we
        # estimate the value according to a heuristic
        if current_depth > cutoff_depth:
            return self.search_problem.heuristic(state, player)
        actions = self.search_problem.get_available_actions(state)
        # check if the minimizer or maximizer is starting
        if player == 0:
            v = -float('inf')
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.alpha_beta_helper_timed(new_state, current_depth + 1, alpha, beta, cutoff_depth, start_time, time_limit)
                v = max(new_v, v) # maximizer!
                if v >= beta: # if value is greater than the min then prune
                    return v
                alpha = max(alpha, v)
            return v
        else:
            v = float('inf')
            for action in actions:
                new_state = self.search_problem.transition(state, action)
                new_v = self.alpha_beta_helper_timed(new_state, current_depth + 1, alpha, beta, cutoff_depth, start_time, time_limit)
                v = min(new_v, v) # minimizer!
                if v <= alpha: # if value is less than the max, then prune
                    return v
                beta = min(beta, v)
            return v

    def __str__(self):
        return f"AlphaBeta w/ depth {self.depth} + " + str(self.search_problem)


class IterativeDeepeningAgent(GameAgent):
    def __init__(self, cutoff_time=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.cutoff_time = cutoff_time
        self.search_problem = search_problem

    def get_move(self, game_state, time_limit):
        """
        Get move of agent for given game state using iterative deepening algorithm (+ alpha-beta).
        Iterative deepening is a search algorithm that repeatedly searches for a solution to a problem,
        increasing the depth of the search with each iteration.

        The advantage of iterative deepening is that you can stop the search based on the time limit, rather than depth.
        The recommended approach is to modify your implementation of Alpha-beta to stop when the time limit is reached
        and run IDS on that modified version.

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # default best_action is pass by nature
        best_action = game_state.size**2
        start_time = time.time()
        end_time = start_time + time_limit
        depth = 1

        while end_time - time.time() > CUSHION:
            try:
                # run alphabeta but with a time restriction
                agent = AlphaBetaAgent(depth, self.search_problem)
                action = agent.get_move_timed(game_state, end_time - time.time() - CUSHION)
            except TimeoutError:
                # return the stored best action in case of timeout
                return best_action
            # only update the move if the move returned is not pass
            if action != game_state.size**2:
                best_action = action
            # reconfigure the depth of the agent
            depth += 1
        return best_action

    def __str__(self):
        return f"IterativeDeepneing + " + str(self.search_problem)
    
class MCTSNode:
    def __init__(self, state, parent=None, children=None, action=None):
        # GameState for Node
        self.state = state

        # Parent (MCTSNode)
        self.parent = parent
        
        # Children List of MCTSNodes
        if children is None:
            children = []
        self.children = children
        
        # Number of times this node has been visited in tree search
        self.visits = 0
        
        # Value of node (number of times simulations from children results in black win)
        self.value = 0
        
        # Action that led to this node
        self.action = action

    def __hash__(self):
        """
        Hash function for MCTSNode is hash of state
        """
        return hash(self.state)
    
class MCTSAgent(GameAgent):
    def __init__(self, c=np.sqrt(2)):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c

        # Initialize Search problem
        self.search_problem = GoProblem()

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        node = MCTSNode(game_state)
        time_limit = 1.0
        start_time = time.time()
        end_time = start_time + time_limit
        # iterate while there is time remaining (with a buffer)
        while end_time - time.time() > CUSHION:
            try:
                leaf = self.select(node, end_time - time.time())
                children = self.expand(leaf, end_time - time.time())
                results = self.simulate(children, end_time - time.time())
                self.backpropogate(results, children, end_time - time.time())
            # if timeout occurs in subfunctions, stop iterating
            except TimeoutError:
                break
        best_action = game_state.size**2
        highest_num_visited = -float('inf')
        # return the action to get to the child with the most visits
        for child in node.children:
            if child.visits > highest_num_visited:
                highest_num_visited = child.visits
                best_action = child.action
        # uncomment the following line to make a lovely heatmap of number of node visits
        # make_heatmap(node, game_state.size)
        return best_action
    
    def select(self, node: MCTSNode, time_remaining: float) -> MCTSNode:
        curr_node = node
        start_time = time.time()
        # while the current node is not a leaf node
        while len(curr_node.children) > 0:
            # check for timeout
            if time.time() - start_time > time_remaining - CUSHION:
                raise TimeoutError()
            # check if the current state is terminal
            if self.search_problem.is_terminal_state(curr_node.state):
                return curr_node
            best_uct = -float('inf')
            best_node = None
            # iterate through each child, finding the one that optimizes the uct
            for node in curr_node.children:
                uct = node.value / node.visits + self.c * np.sqrt(np.log(curr_node.visits) / node.visits)
                if uct > best_uct:
                    best_node = node
                    best_uct = uct
            # choose the child with the best uct value
            curr_node = best_node
        return curr_node

    def expand(self, leaf: MCTSNode, time_remaining: float) -> list[MCTSNode]:
        start_time = time.time()
        # check if the state is terminal
        if self.search_problem.is_terminal_state(leaf.state):
            return [leaf]
        children = []
        state = leaf.state
        actions = self.search_problem.get_available_actions(state)
        # iterate through possible actions, add all children to tree
        for action in actions:
            # check for timeout
            if time.time() - start_time > time_remaining - CUSHION:
                raise TimeoutError()
            # transition to the next state
            next_state = self.search_problem.transition(state, action)
            # add the node to the tree
            new_node = MCTSNode(next_state, leaf, None, action)
            leaf.children.append(new_node)
            children.append(new_node)
        return children
    
    def simulate(self, children: list[MCTSNode], time_remaining: float):
        start_time = time.time()
        results = []
        # iterate through the children
        for child in children:
            curr_state = child.state
            # iterate until a terminal state is reached
            while not self.search_problem.is_terminal_state(curr_state):
                # check for timeout
                if time.time() - start_time > time_remaining - CUSHION:
                    raise TimeoutError()
                # apply uniform random policy to choose an action
                action = random.choice(self.search_problem.get_available_actions(curr_state))
                # transition to that new state
                curr_state = self.search_problem.transition(curr_state, action)
            # add the result to the list
            results.append(self.search_problem.get_result(curr_state))
        return results
    
    def backpropogate(self, results: list, children: list[MCTSNode], time_remaining: float):
        start_time = time.time()
        # backpropogate the list of children, and their corresponding results
        for i, result in enumerate(results):
            child = children[i]
            curr_node = child
            # loop through each node's parent until the root node
            while curr_node is not None:
                # check for timeout
                if time.time() - start_time > time_remaining - CUSHION:
                    raise TimeoutError()
                # increment visits
                curr_node.visits += 1
                if result == -1 and curr_node.state.player_to_move() == 0:
                    curr_node.value += 1
                elif result == 1 and curr_node.state.player_to_move() == 1:
                    curr_node.value += 1
                curr_node = curr_node.parent

    def __str__(self):
        return "MCTS"

class CustomAgent(GameAgent):
    def __init__(self, c=np.sqrt(2)):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c
        # optimization structs :)))
        self.search_problem = GoProblem()
        self.opening_book : Dict[GoState, Action] = {}
        self.transposition_table : Dict[GoState, float] = {}
        self.curr_node = None

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """

        # opening book: check if there is a solid opening book action if we are in the first few moves
        pieces_on_board = np.sum(game_state.get_pieces_array(game_state.player_to_move()))
        if pieces_on_board < OPENING_BOOK_THRESHOLD:
            opening_book_action = self.get_opening_move(game_state)
            if opening_book_action is not None:
                return opening_book_action
        
        # time optimization: use an exponentially higher proportion of time_limit
        # from 0.1 to 1.0 depending on how many pieces are on the board for the player
        scale = 0.1 + 0.9 * (1 - math.exp(TIME_LIMIT_CURVE_CONST * pieces_on_board / game_state.size**2))
        end_time = time.time() + scale * time_limit

        # time optimization: if the action captures a sufficiently large number of
        # pieces, we just return it rather than searching
        for action in self.search_problem.get_available_actions(game_state):
            next_state = self.search_problem.transition(game_state, action)
            if self.get_num_captured(game_state, next_state) > CAPTURE_THRESHOLD:
                return action
        
        # check if the previous search tree can be updated to one of the child nodes
        # and then reused
        self.update_search_tree(game_state)
    
        best_action = game_state.size**2
        highest_num_visited = -float('inf')
        while end_time - time.time() > CUSHION:
            try:
                leaf = self.select(self.curr_node, end_time)
                children = self.expand(leaf, end_time)
                results = self.simulate(children, end_time)
                self.backpropogate(results, children, end_time)
                # return the action to get to the child with the most visits
                for child in self.curr_node.children:
                    if child.visits > highest_num_visited:
                        highest_num_visited = child.visits
                        best_action = child.action

            # if timeout occurs in subfunctions, stop iterating
            except TimeoutError:
                break
        # update the curr_node to the best child for reuse in tree
        child_subtree_found = False
        for child in self.curr_node.children:
            if child.action == best_action:
                self.curr_node = child
                child_subtree_found = True
        # most of the time the child will be found, but in case of passes, there won't
        # be an associated node
        if child_subtree_found is False:
            self.curr_node = None
        # uncomment the following line to make a lovely heatmap of number of node visits
        # make_heatmap(node, game_state.size)
        return best_action
    
    def select(self, node: MCTSNode, end_time: float) -> MCTSNode:
        curr_node = node
        # while the current node is not a leaf node
        while len(curr_node.children) > 0:
            # check for timeout
            if time.time() > end_time - CUSHION:
                raise TimeoutError()
            # check if the current state is terminal
            if self.search_problem.is_terminal_state(curr_node.state):
                return curr_node
            best_uct = -float('inf')
            best_node = None
            # iterate through each child, finding the one that optimizes the uct
            for n in curr_node.children:
                # idk if this is right but it fixes the divide by 0 glitch
                if n.visits == 0:
                    uct = float('inf')
                else:
                    uct = n.value / n.visits + self.c * np.sqrt(np.log(curr_node.visits) / n.visits)
                if uct > best_uct:
                    best_node = n
                    best_uct = uct
            # choose the child with the best uct value
            curr_node = best_node
        return curr_node

    def expand(self, leaf: MCTSNode, end_time: float) -> list[MCTSNode]:
        # check if the state is terminal
        if self.search_problem.is_terminal_state(leaf.state):
            return [leaf]
        children = []
        state = leaf.state
        actions = self.search_problem.get_available_actions(state)
        # iterate through possible actions, add all children to tree
        for action in actions:
            # check for timeout
            if time.time() > end_time - CUSHION:
                raise TimeoutError()
            # transition to the next state
            next_state = self.search_problem.transition(state, action)
            # add the node to the tree
            new_node = MCTSNode(next_state, leaf, None, action)
            leaf.children.append(new_node)
            children.append(new_node)
        return children
    
    def simulate(self, children: list[MCTSNode], end_time: float):
        results = []
        # iterate through the children
        for child in children:
            # if the child is in the transposition table, no need to simulate
            if repr(child.state) in self.transposition_table:
                results.append(self.transposition_table[repr(child.state)])
            else:     
                curr_state = child.state
                # iterate until a terminal state is reached
                while not self.search_problem.is_terminal_state(curr_state):
                    # check for timeout
                    if time.time() > end_time - CUSHION:
                        raise TimeoutError()
                    action = random.choice(self.search_problem.get_available_actions(curr_state))
                    # transition to that new state
                    curr_state = self.search_problem.transition(curr_state, action)
                # add the result to the list
                result = self.search_problem.get_result(curr_state)
                results.append(result)
                # add to the transposition table
                self.transposition_table[repr(curr_state)] = result
        return results
    
    def backpropogate(self, results: list, children: list[MCTSNode], end_time: float):
        # backpropogate the list of children, and their corresponding results
        for i, result in enumerate(results):
            child = children[i]
            curr_node = child
            # loop through each node's parent until the root node
            while curr_node is not None:
                # check for timeout
                if time.time() > end_time - CUSHION:
                    raise TimeoutError()
                # increment visits
                curr_node.visits += 1
                if result == -1 and curr_node.state.player_to_move() == 0:
                    curr_node.value += 1
                elif result == 1 and curr_node.state.player_to_move() == 1:
                    curr_node.value += 1
                curr_node = curr_node.parent
    
    def update_search_tree(self, game_state):
        # update the instance's current_node if an applicable child is found
        # in the search tree
        if self.curr_node is not None:
            subtree_found = False
            for child in self.curr_node.children:
                if repr(child.state) == repr(game_state):
                    subtree_found = True
                    self.curr_node = child
                    self.curr_node.parent = None
        # otherwise, jump ship and start a new search tree
            if subtree_found is False:
                self.curr_node = MCTSNode(game_state)
        else:
            self.curr_node = MCTSNode(game_state)

    def get_num_captured(self, state: GoState, next_state: GoState):
        # calculate the number of pieces a given player would capture in a move
        opponent_num = next_state.player_to_move()
        return np.sum(state.get_pieces_array(opponent_num)) - np.sum(next_state.get_pieces_array(opponent_num))
    
    def get_opening_move(self, game_state : GoState) -> Action:
        # load opening book if not already loaded; code cribbed from use of
        # pickle in the supervised learning part of the assignment
        # (supervised_learning.ipynb)
        if not self.opening_book:
            with open('opening_book.pkl', 'rb') as f:
                self.opening_book = pickle.load(f)
        # if an opening move can be found, return the best precalculated move.
        # note: after a frustrating amt of hours I found out that the GoState has
        # a repr function that makes it hashable
        if repr(game_state) in self.opening_book:
            return self.opening_book[repr(game_state)]
        return None

    def __str__(self):
        return "Custom Agent 42.4"

def create_value_agent_from_model():
    """
    Create agent object from saved model. This (or other methods like this) will be how your agents will be created in gradescope and in the final tournament.
    """

    model_path = "value_model.pt"
    feature_size = 100
    model = load_model(model_path, ValueNetwork(feature_size))
    heuristic_search_problem = GoProblemLearnedHeuristic(model)

    learned_agent = MinimaxAgent(1, heuristic_search_problem)

    return learned_agent

def get_final_agent_5x5():
    """Called to construct agent for final submission for 5x5 board"""
    return CustomAgent()

def get_final_agent_9x9():
    """Called to construct agent for final submission for 9x9 board"""
    return MCTSAgent()

def make_heatmap(node: MCTSNode, board_size: int):
    """
    Generate a heatmap of the number of visits for an MCTSNode
    using matplotlib
    
    Args:
        node (MCTSNode): the root node 
        board_size (int): the size of one dimension of the board
    """
    data = np.zeros((board_size, board_size))
    _, heatmap = plt.subplots()
    # each node corresponds to a game cell
    for n in node.children:
        # only up to board_size - 1 space in the heatmap, so
        # exclude the pass action
        if n.action == board_size ** 2:
            continue
        row = n.action // board_size
        col = n.action % board_size
        data[row, col] = n.visits
        # display number of visits
        heatmap.text(col, row, data[row, col],
                       ha="center", va="center", color="w")

    heatmap.imshow(data)
    # set up axis labels, and title
    heatmap.set_title("MCTS Node Number of Visits Heatmap")
    heatmap.set_xlabel("Column")
    heatmap.set_ylabel("Row")
    # had to manually set y-labels because matplotlib was being funky
    heatmap.set_yticklabels([5, 4, 3, 2, 1, 0])
    plt.show()
    