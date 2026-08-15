#ifndef GUARD_BATTLE_AI_POLICY_H
#define GUARD_BATTLE_AI_POLICY_H

// A learned move-choice policy, distilled from an MCTS teacher.
//
// The network replaces the score-based decision in BattleAI_ChooseMoveOrAction
// and the heuristic in ShouldSwitch for trainers that opt in. It is a single
// forward pass through a 116 -> 96 -> 9 network in int16 fixed point: a few
// thousand multiply-accumulates, once per turn, which is nothing against a
// frame budget.
//
// The head has nine slots: 0-3 are the four move slots, 4-8 are the first five
// healthy benched Pokemon in party order.

#define AI_POLICY_ACTION_NONE 0xFF

// Build switch. Set to 0 for a stock build with the vanilla script AI, which is
// what the IPS patch is diffed against - the patch has to be relative to a ROM
// someone can actually produce from unmodified sources.
#ifndef AI_POLICY_ENABLED
#define AI_POLICY_ENABLED 1
#endif

// TRUE when this battle should use the learned policy at all. Gated on the
// trainer's own aiFlags, so opting a trainer in is a one-line change in
// trainers.h and the vanilla script AI still runs for everyone else.
bool32 AiPolicy_IsActive(void);

// The policy's preferred action for the AI battler, as a head slot, or
// AI_POLICY_ACTION_NONE if the policy is inactive or has nothing legal.
u8 AiPolicy_ChooseAction(void);

// TRUE if `action` is a switch slot, and writes the party index to *outMonId.
bool32 AiPolicy_ActionIsSwitch(u8 action, u8 *outMonId);

#endif // GUARD_BATTLE_AI_POLICY_H
