package com.grievance.ai.controller;

import com.grievance.ai.dto.ComplaintResponseDto;
import com.grievance.ai.dto.ComplaintSubmissionDto;
import com.grievance.ai.model.User;
import com.grievance.ai.repository.UserRepository;
import com.grievance.ai.service.ComplaintService;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/complaints")
@RequiredArgsConstructor
@CrossOrigin(origins = "*")
public class ComplaintController {

    private final ComplaintService complaintService;
    private final UserRepository userRepository;

    @PostMapping("/submit")
    public ResponseEntity<ComplaintResponseDto> submitComplaint(
            @AuthenticationPrincipal UserDetails userDetails,
            @Valid @RequestBody ComplaintSubmissionDto dto
    ) {
        User user = userRepository.findByEmail(userDetails.getUsername())
                .orElseThrow(() -> new IllegalArgumentException("User not authenticated"));

        return ResponseEntity.ok(complaintService.submitComplaint(user.getId(), dto));
    }

    @GetMapping("/my")
    public ResponseEntity<List<ComplaintResponseDto>> getMyComplaints(
            @AuthenticationPrincipal UserDetails userDetails
    ) {
        User user = userRepository.findByEmail(userDetails.getUsername())
                .orElseThrow(() -> new IllegalArgumentException("User not authenticated"));

        return ResponseEntity.ok(complaintService.getUserComplaints(user.getId()));
    }

    @GetMapping("/{id}")
    public ResponseEntity<ComplaintResponseDto> getComplaintById(@PathVariable Long id) {
        return ResponseEntity.ok(complaintService.getComplaintById(id));
    }
}

