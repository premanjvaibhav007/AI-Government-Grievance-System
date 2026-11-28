package com.grievance.ai.dto;

import jakarta.validation.constraints.NotBlank;
import lombok.*;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
public class OverrideDto {
    @NotBlank
    private String newPriority;

    private String newStatus;
    private Long departmentId;

    @NotBlank
    private String remarks;
}

